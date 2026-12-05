// Authored for Strata; repository LICENSE applies. Exercises the production
// upload helper and ExpertCache, not model arithmetic or session rollback.
#include "strata/prefill/expert_bank_upload.hpp"
#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
#include "strata/prefill/expert_rolling_upload.hpp"
#endif
#include "strata/prefill/draft_uploads.hpp"
#include "strata/sycl/checked_cleanup.hpp"
#include "strata/sycl/command_profile.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <sys/mman.h>
#include <time.h>
#include <iostream>
#include <vector>

namespace pd = strata::prefill::detail;
namespace sb = strata::sycl_backend;
constexpr uint32_t Guard = 0xa5a5a5a5;
constexpr size_t G = 64;
void need(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
uint32_t value(int expert, size_t word, unsigned generation) {
    uint32_t x = uint32_t(word) * 747796405u ^ uint32_t(expert + 1) * 2891336453u ^ generation * 277803737u;
    x ^= x >> 16; x *= 2246822519u;
    return x ^ (x >> 13);
}
struct Stop {};

void run(int capacity, size_t stride, int experts, unsigned layers, bool unwind, size_t source_stride = 0) {
    if (!source_stride) source_stride = stride;
    auto runtime = sb::runtime_for();
    auto& q = runtime->compute();
    std::vector<uint32_t> host(size_t(512) * source_stride / 4 + 2 * G, Guard);
    auto* slab = reinterpret_cast<uint8_t*>(host.data() + G);
    const size_t slab_bytes = size_t(512) * source_stride, words = source_stride / 4 - 1;
    strata::core::ExpertCache cache;
    std::string error;
    if (!cache.open_uninitialized(capacity, 1, 512, int64_t(stride), error))
        throw std::runtime_error(error);
    sb::Allocation status_owner(runtime, 4, sb::MemoryKind::Device);
    auto* status = status_owner.as<uint32_t>();
    pd::ExpertBankSlots slots(capacity);
    uint32_t observed = ~uint32_t(0);
    unsigned drains = 0, cancellations = 0;
    uint64_t uploads = 0, hits = 0, consumers = 0;
    for (unsigned generation = 1; generation <= layers; ++generation) {
        // Previous generation's queue was checked before changing the slab/map.
        slots.reset();
        for (int e = 0; e < 512; ++e)
            for (size_t i = 0; i < source_stride / 4; ++i)
                host[G + size_t(e) * source_stride / 4 + i] = value(e, i, generation);
        bool unwound = false;
        try {
            pd::DraftUploadGuard lease([&] { runtime->wait(); ++drains; return true; },
                [] { sb::cleanup_fail_stop("expert-bank fixture retirement"); });
            lease.arm();
            q.memset(cache.device_slot(0), 0xa5, size_t(cache.bytes()));
            q.memset(status, 0, 4);
            for (int round = 0; round < 2; ++round) for (int e = 0; e < experts; ++e) {
                const auto ticket = pd::stage_expert_bank(slots, cache, slab, slab_bytes,
                    stride, words * 4, e, &q, source_stride);
                uploads += ticket.upload; hits += !ticket.upload;
                need(cache.slot_of(0, e) < 0, "private scratch/permanent map leaked to general cache");
                const auto* blob = reinterpret_cast<const uint32_t*>(cache.device_slot(ticket.slot));
                // Two queued readers before the next scratch overwrite model
                // multiple consumers without adding a wait after each expert.
                for (int job = 0; job < 2; ++job) {
                    const size_t global = (words + 255) / 256 * 256;
                    q.parallel_for(sycl::nd_range<1>(global, 256), [=](sycl::nd_item<1> item) {
                        const size_t i = item.get_global_linear_id();
                        const bool bad = i < words && blob[i] != value(e, i, generation);
                        const bool any = sycl::any_of_group(item.get_group(), bad);
                        if (item.get_local_linear_id() == 0 && any)
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                sycl::memory_scope::device, sycl::access::address_space::global_space>(*status).fetch_or(1);
                    });
                    ++consumers;
                }
                if (unwind && e == 4) {
                    q.memcpy(&observed, status, 4);
                    throw Stop{}; // slab/cache/status destinations outlive checked lease
                }
            }
            const auto* base = reinterpret_cast<const uint32_t*>(cache.device_slot(0));
            q.parallel_for(sycl::range<1>(size_t(capacity)), [=](sycl::id<1> item) {
                if (base[(size_t(item[0]) + 1) * (stride / 4) - 1] != Guard)
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                        sycl::memory_scope::device, sycl::access::address_space::global_space>(*status).fetch_or(2);
            });
            q.memcpy(&observed, status, 4);
            runtime->wait(); ++drains; lease.retire();
        } catch (const Stop&) { unwound = true; ++cancellations; }
        need(unwound == unwind && observed == 0, "queued reader, guard or unwind result failed");
        for (size_t i = 0; i < G; ++i)
            need(host[i] == Guard && host[host.size() - 1 - i] == Guard, "host guard changed");
        for (int e = 0; e < 512; ++e)
            for (size_t i = 0; i < source_stride / 4; ++i)
                need(host[G + size_t(e) * source_stride / 4 + i] == value(e, i, generation), "immutable slab changed");
    }
    if (!unwind) {
        const uint64_t permanent = uint64_t(std::min(capacity - 1, experts));
        need(uploads == layers * (2 * uint64_t(experts) - permanent) && hits == layers * permanent,
            "permanent/scratch admission totals");
    }
    need(drains == layers && cancellations == (unwind ? layers : 0), "checked retirement count");
    unsigned rejects = 0;
    auto reject = [&](auto action) {
        bool caught = false;
        try { action(); } catch (const std::invalid_argument&) { caught = true; }
        need(caught, "invalid admission accepted"); ++rejects;
    };
    reject([&] { pd::stage_expert_bank(slots, cache, slab, slab_bytes - 1, stride, words * 4, 0, &q, source_stride); });
    reject([&] { pd::stage_expert_bank(slots, cache, slab, slab_bytes, stride, stride + 1, 0, &q, source_stride); });
    reject([&] { pd::stage_expert_bank(slots, cache, slab, slab_bytes, stride, words * 4, 512, &q, source_stride); });
    reject([&] { pd::stage_expert_bank(slots, cache, nullptr, slab_bytes, stride, words * 4, 0, &q, source_stride); });
    reject([&] { pd::stage_expert_bank(slots, cache, slab, slab_bytes, stride, words * 4, 0, nullptr, source_stride); });
    pd::ExpertBankSlots wrong(capacity == 1 ? 2 : 1);
    reject([&] { pd::stage_expert_bank(wrong, cache, slab, slab_bytes, stride, words * 4, 0, &q, source_stride); });
    sycl::queue foreign{sycl::context{runtime->device()}, runtime->device(), sycl::property::queue::in_order{}};
    reject([&] { pd::stage_expert_bank(slots, cache, slab, slab_bytes, stride, words * 4, 0, &foreign, source_stride); });
    if (source_stride != stride) {
        reject([&] { pd::stage_expert_bank(slots, cache, slab, slab_bytes, stride, words * 4, 0, &q, source_stride - 8); });
        reject([&] { pd::stage_expert_bank(slots, cache, slab, slab_bytes, stride, words * 4, 0, &q, stride); });
    }
    runtime->wait();
    std::cout << "expert_bank_case slots=" << capacity << " stride=" << stride << " experts=" << experts
        << " source_stride=" << source_stride
        << " layers=" << layers << " uploads=" << uploads << " hits=" << hits << " consumers=" << consumers
        << " unwind=" << cancellations << " admission_rejections=" << rejects
        << " status=" << observed << " immutable_slab=PASS guards=PASS private_map=PASS checked_drain=PASS\n";
}

// Exercise the production private view through checked transitions in ONE
// allocation. The source stride and destination stride deliberately differ.
void run_private(int backing_slots, uint64_t backing_stride, int experts,
                 const std::vector<uint64_t>& strides, uint64_t source_stride, bool unwind, bool full_copy=false, bool staged=false, bool custom_queue=false) {
    auto runtime = sb::runtime_for();
    auto q = custom_queue ? runtime->make_queue(true) : runtime->compute();
    auto drain = [&] { q.wait_and_throw(); runtime->check(); runtime->wait(); };
    const uint64_t slab_bytes = 512 * source_stride;
    std::vector<uint32_t> host(size_t(slab_bytes/4)+2*G,Guard);
    auto* slab = reinterpret_cast<uint8_t*>(host.data()+G);
    strata::core::ExpertCache cache;
    std::string error;
    if (!cache.open_uninitialized(backing_slots,1,512,int64_t(backing_stride),error))
        throw std::runtime_error(error);
    sb::Allocation status_owner(runtime,4,sb::MemoryKind::Device);
    auto* status = status_owner.as<uint32_t>();
    uint32_t observed = ~uint32_t(0);
    std::unique_ptr<pd::ExpertUploadStaging> staging;
    if (staged) staging.reset(new pd::ExpertUploadStaging(cache.device_slot(0),
        size_t(cache.bytes()), size_t(source_stride), &q));
    uint64_t uploads=0,hits=0,consumers=0,expected_uploads=0,expected_hits=0;
    unsigned drains=0,cancellations=0;
    for (size_t layer=0;layer<strides.size();++layer) {
        // The previous iteration's lease drained before rebinding these views
        // or changing host source bytes. No layer allocation/reallocation.
        pd::PrivateExpertBank bank(cache,strides[layer]);
        const auto geometry=bank.layout();
        pd::ExpertBankSlots slots(geometry.slots,geometry.full_fit());
        const auto blob_bytes=std::min(source_stride,geometry.stride)-(full_copy?0:4);
        const auto words=size_t(blob_bytes/4);
        const auto generation=unsigned(layer+1);
        for (int e=0;e<512;++e)
            for (size_t i=0;i<size_t(source_stride/4);++i)
                host[G+size_t(e)*size_t(source_stride/4)+i]=value(e,i,generation);
        bool unwound=false;
        try {
            pd::DraftUploadGuard lease([&] {drain();++drains;return true;},
                [] {sb::cleanup_fail_stop("private expert-bank retirement");});
            lease.arm();
            q.memset(cache.device_slot(0),0xa5,size_t(cache.bytes()));
            q.memset(status,0,4);
            for (int round=0;round<2;++round) for (int e=0;e<experts;++e) {
                const auto ticket=pd::stage_private_expert_bank(slots,bank,slab,slab_bytes,
                    blob_bytes,e,&q,source_stride,staging.get());
                uploads+=ticket.upload;hits+=!ticket.upload;
                need(cache.slot_of(0,e)<0,"private map leaked into general cache");
                const auto* blob=reinterpret_cast<const uint32_t*>(bank.device_slot(ticket.slot));
                for (int job=0;job<2;++job) {
                    const size_t global=(words+255)/256*256;
                    q.parallel_for(sycl::nd_range<1>(global,256),[=](sycl::nd_item<1> item) {
                        const size_t i=item.get_global_linear_id();
                        const bool bad=i<words && blob[i]!=value(e,i,generation);
                        const bool any=sycl::any_of_group(item.get_group(),bad);
                        if (item.get_local_linear_id()==0 && any)
                            sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,
                                sycl::memory_scope::device,sycl::access::address_space::global_space>(*status).fetch_or(1);
                    });
                    ++consumers;
                }
                if (unwind && e==4) {
                    q.memcpy(&observed,status,4);
                    throw Stop{};
                }
            }
            const auto* base=reinterpret_cast<const uint32_t*>(cache.device_slot(0));
            // Check every padding word, including the unused backing tail.
            q.parallel_for(sycl::range<1>(size_t(geometry.backing_bytes/4)),[=](sycl::id<1> item) {
                const uint64_t at=uint64_t(item[0])*4;
                if ((at>=geometry.used_bytes || at%geometry.stride>=blob_bytes) &&
                    base[item[0]]!=Guard)
                    sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,
                        sycl::memory_scope::device,sycl::access::address_space::global_space>(*status).fetch_or(2);
            });
            q.memcpy(&observed,status,4);
            drain();++drains;lease.retire();
        } catch (const Stop&) {unwound=true;++cancellations;}
        need(unwound==unwind && observed==0,"private bank reader/guard/unwind failed");
        for (size_t i=0;i<G;++i)
            need(host[i]==Guard && host[host.size()-1-i]==Guard,"private source guard changed");
        for (int e=0;e<512;++e)
            for (size_t i=0;i<size_t(source_stride/4);++i)
                need(host[G+size_t(e)*size_t(source_stride/4)+i]==value(e,i,generation),"private immutable source changed");
        const auto permanent=uint64_t(std::min(experts,geometry.slots-(geometry.full_fit()?0:1)));
        expected_uploads+=2*uint64_t(experts)-permanent;expected_hits+=permanent;
    }
    if (staging) {
        staging->check_guards();
        need(staging->copies()==uploads,"staging upload admission count");
    }
    if (!unwind) need(uploads==expected_uploads && hits==expected_hits,"private upload/reuse totals");
    need(drains==strides.size() && cancellations==(unwind?strides.size():0),"private checked retirement count");
    unsigned rejects=0;
    auto reject=[&](auto action) {
        bool caught=false;
        try {action();} catch (const std::invalid_argument&) {caught=true;}
        need(caught,"private invalid admission accepted");++rejects;
    };
    pd::PrivateExpertBank bank(cache,strides[0]);
    pd::ExpertBankSlots slots(bank.layout().slots,bank.layout().full_fit());
    reject([&] {pd::stage_private_expert_bank(slots,bank,slab,slab_bytes-1,4,0,&q,source_stride);});
    reject([&] {pd::stage_private_expert_bank(slots,bank,slab,slab_bytes,bank.layout().stride+1,0,&q,source_stride);});
    reject([&] {pd::stage_private_expert_bank(slots,bank,slab,slab_bytes,4,512,&q,source_stride);});
    reject([&] {pd::stage_private_expert_bank(slots,bank,nullptr,slab_bytes,4,0,&q,source_stride);});
    reject([&] {pd::stage_private_expert_bank(slots,bank,slab,slab_bytes,4,0,nullptr,source_stride);});
    pd::ExpertBankSlots wrong(bank.layout().slots==1?2:1);
    reject([&] {pd::stage_private_expert_bank(wrong,bank,slab,slab_bytes,4,0,&q,source_stride);});
    sycl::queue foreign{sycl::context{runtime->device()},runtime->device(),sycl::property::queue::in_order{}};
    reject([&] {pd::stage_private_expert_bank(slots,bank,slab,slab_bytes,4,0,&foreign,source_stride);});
    reject([&] {pd::stage_private_expert_bank(slots,bank,slab,slab_bytes,4,0,&q,source_stride-4);});
    reject([&] {(void)bank.device_slot(bank.layout().slots);});
    cache.enable_scratch_loan_tracking();
    reject([&] {(void)bank.device_slot(0);});
    reject([&] {pd::PrivateExpertBank invalid(cache,strides[0]);});
    drain();
    std::cout<<"expert_bank_private_case backing_slots="<<backing_slots<<" backing_stride="<<backing_stride
        <<" source_stride="<<source_stride<<" experts="<<experts<<" layers="<<strides.size()
        <<" uploads="<<uploads<<" hits="<<hits<<" consumers="<<consumers<<" unwind="<<cancellations
        <<" admission_rejections="<<rejects<<" status="<<observed<<" full_copy="<<int(full_copy)
        <<" staged="<<staged<<" custom_queue="<<custom_queue<<" immutable_slab=PASS guards=PASS private_map=PASS checked_drain=PASS\n";
}

void run_private_enqueue_failure() {
    auto runtime=sb::runtime_for();auto& q=runtime->compute();
    strata::core::ExpertCache cache;std::string error;
    if (!cache.open_uninitialized(4,1,512,256,error)) throw std::runtime_error(error);
    pd::PrivateExpertBank bank(cache,256);pd::ExpertBankSlots slots(4);
    std::vector<uint8_t> slab(512*256,0x7b),observed(4*256,0);
    unsigned attempts=0,drains=0;bool rejected=false,pending_rejected=false;
    try {
        pd::DraftUploadGuard lease([&] {runtime->wait();++drains;return true;},
            [] {sb::cleanup_fail_stop("private enqueue rejection retirement");});
        lease.arm();
        q.memset(cache.device_slot(0),0xa5,4*256);
        q.memcpy(observed.data(),cache.device_slot(0),observed.size());
        try {
            pd::stage_private_expert_bank_enqueue(slots,bank,slab.data(),slab.size(),256,0,&q,256,
                [&](void* dst,const void* src,size_t bytes,void* stream) {
                    need(dst==bank.device_slot(0) && src==slab.data() && bytes==256 && stream==&q,
                        "wrong rejected upload arguments");
                    ++attempts;return false; // no provider fault or device reset
                });
        } catch (const std::runtime_error& e) {
            rejected=std::string(e.what())=="private expert bank upload enqueue failed";
        }
        need(rejected && slots.permanent_used()==0,"failed enqueue published a private mapping");
        try {(void)slots.begin(0);} catch (const std::invalid_argument&) {pending_rejected=true;}
        need(pending_rejected,"ambiguous upload was retryable");
        throw Stop{}; // normal error unwind must retire already-queued work
    } catch (const Stop&) {}
    need(attempts==1 && drains==1 && std::all_of(observed.begin(),observed.end(),
        [](uint8_t byte) {return byte==0xa5;}),"enqueue rejection failed checked retirement");
    std::cout<<"expert_bank_private_enqueue_failure attempts=1 published=0 pending_rejected=PASS checked_drain=PASS\n";
}

#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
enum class RollingExit { read, cancel, exception };

void prefill_rolling_upload_case(RollingExit exit) {
    constexpr size_t stride = 512, payload = 256;
    auto runtime = sb::runtime_for();
    auto& queue = runtime->compute();
    std::vector<uint8_t> slab(512 * stride, 0xa5);
    std::fill_n(slab.data(), payload, 0x19);
    std::fill_n(slab.data() + stride, payload, 0x63);
    std::fill_n(slab.data() + 2 * stride, payload, 0xb7);
    std::array<uint8_t, payload> old_reader{}, new_reader{};
    std::array<uint8_t, 2 * stride> retained{};
    strata::core::ExpertCache cache;
    std::string error;
    if (!cache.open_uninitialized(2, 1, 512, stride, error)) throw std::runtime_error(error);
    pd::PrivateExpertBank bank(cache, stride);
    pd::ExpertBankSlots slots(2);
    pd::PrefillRollingUpload rolling(queue);
    unsigned drains = 0;
    const auto submit = [&] {
        pd::DraftUploadGuard lease([&] {
            std::exception_ptr compute_error;
            try { runtime->wait(); } catch (...) { compute_error = std::current_exception(); }
            rolling.wait();
            if (compute_error) std::rethrow_exception(compute_error);
            ++drains;
            return true;
        }, [] { sb::cleanup_fail_stop("prefill rolling upload retirement"); });
        lease.arm();
        queue.memset(cache.device_slot(0), 0xa5, retained.size());
        const auto permanent = pd::stage_private_expert_bank(slots, bank, slab.data(),
            slab.size(), payload, 0, &queue, stride);
        const auto previous = pd::stage_private_expert_bank(slots, bank, slab.data(),
            slab.size(), payload, 1, &queue, stride);
        need(permanent.permanent && permanent.slot == 0 && !previous.permanent && previous.slot == 1,
            "wrong prefill rolling slot geometry");
        queue.memcpy(old_reader.data(), bank.device_slot(previous.slot), payload);
        rolling.enqueue(slots, bank, slab.data(), slab.size(), payload, 2, &queue, stride, previous.slot);
        need(rolling.pending(), "no accepted prefill rolling copy");
        if (exit == RollingExit::cancel) return;
        if (exit == RollingExit::exception) throw Stop{};
        const auto next = rolling.consume(2);
        need(next.expert == 2 && next.slot == 1 && next.upload && !next.permanent && !rolling.pending(),
            "wrong prefill rolling first reader");
        queue.memcpy(new_reader.data(), bank.device_slot(next.slot), payload);
    };
    bool unwound = false;
    try { submit(); } catch (const Stop&) { unwound = true; }
    need(drains == 1 && unwound == (exit == RollingExit::exception) &&
            rolling.pending() == (exit != RollingExit::read),
        "prefill rolling exit did not retire accepted work");
    runtime->wait(queue.memcpy(retained.data(), cache.device_slot(0), retained.size()));
    slots.reset();
    need(cache.slot_of(0, 2) < 0 &&
            std::equal(slab.begin() + stride, slab.begin() + stride + payload, old_reader.begin()) &&
            std::equal(slab.begin(), slab.begin() + stride, retained.begin()) &&
            std::equal(slab.begin() + 2 * stride, slab.begin() + 3 * stride, retained.begin() + stride) &&
            (exit != RollingExit::read ||
                std::equal(slab.begin() + 2 * stride, slab.begin() + 2 * stride + payload, new_reader.begin())),
        "prefill rolling copy changed prior reader, final bytes or guards");
}
#endif


void staging_admissions() {
    auto runtime=sb::runtime_for();auto& q=runtime->compute();
    strata::core::ExpertCache cache;std::string error;
    if(!cache.open_uninitialized(4,1,512,512,error))throw std::runtime_error(error);
    std::vector<uint8_t> source(512,0x3b);
    pd::ExpertUploadStaging staging(cache.device_slot(0),size_t(cache.bytes()),256,&q);
    unsigned rejected=0;
    auto reject=[&](auto action){bool caught=false;try{action();}catch(const std::invalid_argument&){caught=true;}
        need(caught,"staging invalid admission accepted");++rejected;};
    reject([&]{staging.enqueue(cache.device_slot(0),nullptr,256,&q);});
    reject([&]{staging.enqueue(cache.device_slot(0),source.data(),0,&q);});
    reject([&]{staging.enqueue(cache.device_slot(0),source.data(),257,&q);});
    reject([&]{staging.enqueue(cache.device_slot(0),source.data(),256,nullptr);});
    reject([&]{staging.enqueue(source.data(),source.data()+256,256,&q);});
    reject([&]{staging.enqueue(cache.device_slot(0),cache.device_slot(1),256,&q);});
    auto other=runtime->make_queue(true);
    reject([&]{staging.enqueue(cache.device_slot(0),source.data(),256,&other);});
    reject([&]{pd::ExpertUploadStaging bad(cache.device_slot(0),size_t(cache.bytes()),0,&q);});
    reject([&]{pd::ExpertUploadStaging bad(cache.device_slot(0),size_t(cache.bytes()),pd::ExpertUploadStaging::maximum_blob+1,&q);});
    sycl::queue foreign{sycl::context{runtime->device()},runtime->device(),sycl::property::queue::in_order{}};
    reject([&]{pd::ExpertUploadStaging bad(cache.device_slot(0),size_t(cache.bytes()),256,&foreign);});
    need(staging.copies()==0,"rejected staging published a copy");
    {
        pd::ExpertUploadStaging retiring(cache.device_slot(0),size_t(cache.bytes()),256,&q);
        for(int i=0;i<17;++i)retiring.enqueue(cache.device_slot(i%4),source.data(),256,&q);
        // Destruction itself retires the final four host-copy events.
    }
    std::vector<uint8_t> observed(256);
    for(int slot=0;slot<4;++slot){q.memcpy(observed.data(),cache.device_slot(slot),observed.size());runtime->wait();
        need(std::all_of(observed.begin(),observed.end(),[](uint8_t v){return v==0x3b;}),"staging destructor copy lifetime");}
    auto custom=runtime->make_queue(true);
    sycl::event tail;
    {
        pd::ExpertUploadStaging retiring(cache.device_slot(0),size_t(cache.bytes()),256,&custom);
        for(int i=0;i<17;++i)retiring.enqueue(cache.device_slot(i%4),source.data(),256,&custom);
        auto* destination=reinterpret_cast<uint32_t*>(cache.device_slot(3));
        tail=custom.single_task([=]{ uint32_t x=7;
            for(int i=0;i<65536;++i)x=(x^(x>>13))*1664525U+1013904223U;
            destination[64]=x; });
        // The destructor must retire the actual custom queue, including tail.
    }
    need(tail.get_info<sycl::info::event::command_execution_status>()==
        sycl::info::event_command_status::complete,"custom queue was not drained by destructor");
    custom.wait_and_throw();runtime->check();
    staging.check_guards();
    std::cout<<"expert_staging_custom_queue destructor_tail_complete=PASS host_copy_owners_live=PASS\n";
    std::cout<<"expert_staging_admissions rejections="<<rejected<<" destructor_inflight=PASS host_guards=PASS\n";
}

// Isolate the actual private-bank upload entrypoint and its queued readers.
// This measures no dequantization/GEMM or model throughput; those need their
// own production-path comparison before model advancement.
class BankTimingMarker;
sycl::event bank_marker(sycl::queue& q) { return q.single_task<BankTimingMarker>([]{}); }
double thread_seconds() {
    timespec t{};need(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)==0,"thread clock");
    return double(t.tv_sec)+double(t.tv_nsec)/1e9;
}
struct ReadonlySlab {
    void* pointer = nullptr;size_t bytes;
    explicit ReadonlySlab(size_t n):bytes(n) {
        pointer=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        need(pointer!=MAP_FAILED,"benchmark source mapping");
    }
    ~ReadonlySlab() { if(pointer && pointer!=MAP_FAILED) munmap(pointer,bytes); }
    ReadonlySlab(const ReadonlySlab&)=delete;
};
void bank_padding_guard(sycl::queue& q,const uint32_t* base,size_t stride,size_t payload,uint32_t* status) {
    need(stride==payload+256 && payload%4==0 && stride<=(16u<<20),"padding guard geometry");
    q.parallel_for(sycl::range<1>(384*64),[=](sycl::id<1> item) {
        const size_t slot=item[0]/64,word=item[0]%64;
        if(base[(slot*stride+payload)/4+word]!=Guard)
            sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,
                sycl::access::address_space::global_space>(*status).fetch_or(2);
    });
}
void bank_padding_guard_smoke() {
    auto runtime=sb::runtime_for();auto q=runtime->make_queue(true);
    sb::Allocation data(runtime,384*512,sb::MemoryKind::Device),flag(runtime,4,sb::MemoryKind::Device);
    auto drain=[&]{q.wait_and_throw();runtime->check();};
    pd::DraftUploadGuard lease([&]{drain();return true;},
        []{sb::cleanup_fail_stop("padding guard fixture retirement");});lease.arm();
    const std::array<int64_t,8> offsets{{-1,252,256,508,191*512+256,191*512+508,383*512+256,383*512+508}};
    for(size_t test=0;test<offsets.size();++test) {
        uint32_t zero=0,observed=~uint32_t(0);
        q.memset(data.data(),0xa5,data.size());q.memset(flag.data(),0,4);
        if(offsets[test]>=0)q.memcpy(data.as<uint8_t>()+offsets[test],&zero,4);
        bank_padding_guard(q,data.as<uint32_t>(),512,256,flag.as<uint32_t>());
        q.memcpy(&observed,flag.data(),4);drain();
        need(observed==(test<2?0u:2u),"padding guard missed boundary or rejected payload bytes");
    }
    for(int mode=0;mode<2;++mode) {
        std::vector<uint8_t> observed_bytes(data.size());
        uint32_t observed=~uint32_t(0);unsigned drains=0;bool unwound=false;
        try {
            pd::DraftUploadGuard check_lease([&]{drain();++drains;return true;},
                []{sb::cleanup_fail_stop("padding exception fixture retirement");});check_lease.arm();
            q.memset(data.data(),0xa5,data.size());q.memset(flag.data(),0,4);
            if(mode==0)q.memcpy(observed_bytes.data(),data.data(),data.size());
            else {
                bank_padding_guard(q,data.as<uint32_t>(),512,256,flag.as<uint32_t>());
                q.memcpy(&observed,flag.data(),4);
            }
            throw Stop{}; // Only a host exception;never a provider/device fault.
        } catch(const Stop&) {unwound=true;}
        need(unwound && drains==1,"padding validation unwind missed checked retirement");
        if(mode==0)need(std::all_of(observed_bytes.begin(),observed_bytes.end(),
            [](uint8_t v){return v==0xa5;}),"D2H validation destination released before drain");
        else need(observed==0,"GPU validation status destination released before drain");
    }
    lease.retire();std::cout<<"padding_guard_cases=8 first_middle_last_boundaries=PASS payload_exclusion=PASS\n"
        <<"padding_guard_unwind_cases=2 checked_drain_before_owner_release=PASS\n";
}
void staging_benchmark(int process, bool custom_queue=false, bool attribution=false,
                       bool device_guard=false, int rounds=9) {
    using Clock=std::chrono::steady_clock;
    auto runtime=sb::runtime_for();
    auto q=custom_queue?runtime->make_queue(true):runtime->compute();
    auto drain=[&]{sb::cpu_wait_profile::blocking(sb::cpu_wait_profile::direct_queue,
        [&]{q.wait_and_throw();});runtime->check();runtime->wait();};
    std::vector<double> clock_ns;
    for (int i=0;i<1000;++i) {const auto a=Clock::now(),b=Clock::now();clock_ns.push_back(std::chrono::duration<double,std::nano>(b-a).count());}
    std::sort(clock_ns.begin(),clock_ns.end());
    need(clock_ns[989]<=10000,"timer p99 above10us");
    for (size_t payload:{size_t(1971200),size_t(2662400)}) {
        const size_t stride=payload+256,slab_bytes=512*stride;
        ReadonlySlab slab(slab_bytes);
        auto* source=static_cast<uint32_t*>(slab.pointer);
        for (int e=0;e<512;++e) for (size_t i=0;i<stride/4;++i)
            source[size_t(e)*(stride/4)+i]=value(e,i,1);
        need(mprotect(slab.pointer,slab_bytes,PROT_READ)==0,"readonly slab protection");
        strata::core::ExpertCache cache;std::string error;
        if(!cache.open_uninitialized(384,1,512,int64_t(stride),error))throw std::runtime_error(error);
        pd::PrivateExpertBank bank(cache,stride);
        pd::ExpertUploadStaging staging(cache.device_slot(0),size_t(cache.bytes()),payload,&q);
        sb::Allocation status_owner(runtime,4,sb::MemoryKind::Device);
        auto* status=status_owner.as<uint32_t>();
        // Keep timing-instrument initialization separate from bank first-use.
        // All five subsequent empty controls and the cold cost are reported.
        const auto setup_begin=Clock::now();bank_marker(q);bank_marker(q);drain();
        const double marker_setup_ms=std::chrono::duration<double,std::milli>(Clock::now()-setup_begin).count();
        std::array<double,5> empty_controls{};double empty_wall_ms=0;
        for (int i=0;i<5;++i) {
            const auto t=Clock::now();bank_marker(q);bank_marker(q);
            drain();empty_controls[size_t(i)]=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
            empty_wall_ms=std::max(empty_wall_ms,empty_controls[size_t(i)]);
        }
        for(int round=-1;round<rounds;++round) for(int order=0;order<2;++order) {
            const int arm=(process+round+2+order)%2;
            drain();pd::ExpertBankSlots slots(384);
            q.memset(cache.device_slot(0),0xa5,size_t(cache.bytes()));q.memset(status,0,4);drain();
            uint64_t uploads=0,hits=0,consumers=0;uint32_t observed=~uint32_t(0);
            const auto copies_before=staging.copies(),bytes_before=staging.copied_bytes();
            double wall=0,cpu=0,queue_ms=0;
            const auto observer_whole_begin=Clock::now();
            { // Observer setup,planning,queries,formatting and destruction are charged below.
                std::unique_ptr<sb::command_profile::Trace> trace;
                if(attribution) {
                    std::cerr<<"staging attribution sample: process="<<process<<" round="<<round
                        <<" arm="<<arm<<" payload="<<payload<<'\n';
                    trace.reset(new sb::command_profile::Trace(&q,1));
                }
                auto frame=trace?trace->begin(0,0):sb::command_profile::Frame{};
                for(int pass=0;pass<2;++pass)for(int e=0;e<512;++e)frame.consider(e,pass*512+e,1);
                const auto marker=bank_marker(q);
                auto cpu_scope=std::make_unique<sb::cpu_wait_profile::Scope>(attribution);
                const auto begin=Clock::now();const double begin_cpu=thread_seconds();
                pd::DraftUploadGuard lease([&]{drain();return true;},
                    []{sb::cleanup_fail_stop("staging benchmark retirement");});lease.arm();
                for(int pass=0;pass<2;++pass)for(int e=0;e<512;++e) {
                    auto upload_tag=frame.tag(sb::command_profile::Kind::expert_upload,e,pass*512+e,1);
                    const auto ticket=pd::stage_private_expert_bank(slots,bank,
                        static_cast<const uint8_t*>(slab.pointer),slab_bytes,payload,e,&q,stride,arm?&staging:nullptr);
                    uploads+=ticket.upload;hits+=!ticket.upload;
                    const auto* blob=reinterpret_cast<const uint32_t*>(bank.device_slot(ticket.slot));
                    const size_t words=payload/4;
                    for(int job=0;job<2;++job) {
                        const size_t global=(words+255)/256*256;
                        auto reader_tag=frame.tag(sb::command_profile::Kind::gather,e,pass*512+e,1);
                        auto event=q.parallel_for(sycl::nd_range<1>(global,256),[=](sycl::nd_item<1> item){
                            const size_t i=item.get_global_linear_id();
                            const bool bad=i<words && blob[i]!=value(e,i,1);
                            const bool any=sycl::any_of_group(item.get_group(),bad);
                            if(item.get_local_linear_id()==0 && any)
                                sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>(*status).fetch_or(1);
                        });sb::command_profile::observe(&q,event);++consumers;
                    }
                }
                {
                    sb::cpu_wait_profile::Host status_enqueue(sb::cpu_wait_profile::moe_status);
                    auto status_tag=frame.tag(sb::command_profile::Kind::status,-1,0,1);
                    auto event=q.memcpy(&observed,status,4);sb::command_profile::observe(&q,event);
                }
                const auto end=bank_marker(q);drain();lease.retire();
                wall=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
                cpu=(thread_seconds()-begin_cpu)*1e3;
                cpu_scope->complete(true);cpu_scope.reset();frame.after_checked_drain();
                const auto a=marker.get_profiling_info<sycl::info::event_profiling::command_end>();
                const auto b=end.get_profiling_info<sycl::info::event_profiling::command_start>();
                need(b>a && uploads==641 && hits==383 && consumers==2048 && observed==0,"timed production bank contract");
                need(staging.copies()-copies_before==(arm?uploads:0) &&
                    staging.copied_bytes()-bytes_before==(arm?uploads*payload:0),"timed staging dispatch counters");
                queue_ms=double(b-a)/1e6;
            } // Frame dies before Trace;its after_checked_drain already retired events.
            const double observer_whole_ms=std::chrono::duration<double,std::milli>(Clock::now()-observer_whole_begin).count();
            staging.check_guards();
            if(device_guard) {
                pd::DraftUploadGuard check_lease([&]{drain();return true;},
                    []{sb::cleanup_fail_stop("GPU padding validation retirement");});check_lease.arm();
                // Same complete padding coverage as the host check,without a
                // full-bank D2H transfer/allocation between measured batches.
                // Payload bytes are independently checked by every reader.
                bank_padding_guard(q,reinterpret_cast<const uint32_t*>(cache.device_slot(0)),
                                   stride,payload,status);
                q.memcpy(&observed,status,4);drain();
                check_lease.retire();
                need(observed==0,"GPU bank padding guard");
            } else {
                std::vector<uint8_t> check(size_t(cache.bytes()));
                // The destination is constructed BEFORE its checked lease so
                // every exceptional exit drains before vector destruction.
                pd::DraftUploadGuard check_lease([&]{drain();return true;},
                    []{sb::cleanup_fail_stop("D2H padding validation retirement");});check_lease.arm();
                q.memcpy(check.data(),cache.device_slot(0),check.size());drain();
                check_lease.retire();
                for(size_t slot=0;slot<384;++slot)for(size_t i=payload;i<stride;++i)
                    need(check[slot*stride+i]==0xa5,"timed bank padding guard");
            }
            for(int e=0;e<512;++e)need(cache.slot_of(0,e)<0,"timed private map leaked");
            const bool eligible=wall>=10 && queue_ms>=10 && empty_wall_ms<=.05*wall;
            std::cout<<std::setprecision(17)<<"{\"kind\":\"staging_bank\",\"process\":"<<process
                <<",\"custom_queue\":"<<(custom_queue?"true":"false")<<",\"round\":"<<round<<",\"order\":"<<order<<",\"arm\":"<<arm
                <<",\"attribution\":"<<(attribution?"true":"false")
                <<",\"device_guard\":"<<(device_guard?"true":"false")<<",\"observer_whole_wall_ms\":"<<observer_whole_ms
                <<",\"payload_bytes\":"<<payload<<",\"source_stride\":"<<stride<<",\"bank_slots\":384"
                <<",\"uploads\":"<<uploads<<",\"hits\":"<<hits<<",\"consumers\":"<<consumers
                <<",\"wall_ms\":"<<wall<<",\"thread_CPU_ms\":"<<cpu<<",\"queue_interval_ms\":"<<queue_ms
                <<",\"marker_setup_wall_ms\":"<<marker_setup_ms<<",\"empty_control_wall_ms\":[";
            for(size_t i=0;i<empty_controls.size();++i)std::cout<<(i?",":"")<<empty_controls[i];
            std::cout<<"],\"empty_control_max_wall_ms\":"<<empty_wall_ms<<",\"timer_p99_ns\":"<<clock_ns[989]
                <<",\"eligible\":"<<(eligible?"true":"false")
                <<",\"guards_and_every_consumer\":true,\"private_map_unchanged\":true,\"model_qualified\":false}\n";
        }
        for(int e=0;e<512;++e)for(size_t i=0;i<stride/4;++i)
            need(source[size_t(e)*(stride/4)+i]==value(e,i,1),"benchmark immutable source");
    }
}

enum class FullfitCopyMode { direct, staged, waited, native0, native1, native1_deferred };

void prefill_fullfit_eager_case(int experts,size_t source_stride,unsigned layers,bool cancel,
                               FullfitCopyMode mode=FullfitCopyMode::direct,
                               pd::PrefillHostStageOrder stage_order=pd::PrefillHostStageOrder::all_before_copy) {
    need(pd::prefill_fullfit_eager_requested(),"eager fixture needs immutable pre-exec eager policy");
    auto runtime=sb::runtime_for();auto& q=runtime->compute();
    constexpr size_t stride=256;
    std::vector<uint32_t> host(512*source_stride/4+2*G,Guard);
    auto* slab=reinterpret_cast<uint8_t*>(host.data()+G);
    std::vector<int32_t> ids;
    for (int e=0;e<experts;++e) ids.push_back(experts==512?e:e*3+2);
    strata::core::ExpertCache cache;std::string error;
    // This general384-slot allocation admits a private512-slot packed view,
    // like the actual full-fit layers;its final64KiB remains a guard.
    if (!cache.open_uninitialized(384,1,512,512,error)) throw std::runtime_error(error);
    pd::PrivateExpertBank bank(cache,stride);
    sb::Allocation scratch(runtime,4096,sb::MemoryKind::Device);
    sb::Allocation status_owner(runtime,4,sb::MemoryKind::Device);
    const bool host_usm = mode != FullfitCopyMode::direct;
    const bool deferred = mode == FullfitCopyMode::native1_deferred;
    const bool wait_for_copies = mode == FullfitCopyMode::waited ||
        mode == FullfitCopyMode::native0 || mode == FullfitCopyMode::native1 || deferred;
    sb::Allocation staging;
    if (host_usm) {
        staging = sb::Allocation(runtime, 512 * source_stride + 256, sb::MemoryKind::Host);
        std::memset(staging.data(), 0xa5, staging.size());
    }
#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
    std::unique_ptr<sb::native_copy::NativeCopyList> native_owner;
    if (mode == FullfitCopyMode::native0 || mode == FullfitCopyMode::native1 || deferred)
        native_owner = std::make_unique<sb::native_copy::NativeCopyList>(q,
            mode == FullfitCopyMode::native0 ? 0 : 1);
    auto* native = native_owner.get();
#else
    sb::native_copy::NativeCopyList* native = nullptr;
#endif
    auto* status=status_owner.as<uint32_t>();
    pd::ExpertBankSlots slots(512,true);
    std::vector<uint32_t> copied(size_t(cache.bytes())/4);
    unsigned drains=0,cancellations=0,rejects=0;
    for (unsigned generation=1;generation<=layers;++generation) {
        slots.reset();
        for (int e=0;e<512;++e) for (size_t i=0;i<source_stride/4;++i)
            host[G+size_t(e)*source_stride/4+i]=value(e,i,generation);
        uint32_t observed=~uint32_t(0);
        std::optional<pd::PrefillFullfitUploadPlan> pending;
        try {
            pd::DraftUploadGuard lease([&]{
#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
                if (native) native->wait();
#endif
                runtime->wait();
                ++drains;
                return true;
            },
                []{sb::cleanup_fail_stop("prefill eager fixture retirement");});lease.arm();
            q.memset(cache.device_slot(0),0xa5,size_t(cache.bytes()));q.memset(status,0,4);
            const auto receipt=pd::stage_prefill_fullfit_eager(slots,bank,slab,512*source_stride,
                source_stride,ids,&q,{{scratch.data(),scratch.size()}},
                host_usm ? &staging : nullptr, native, wait_for_copies, deferred ? &pending : nullptr, stage_order);
            need(receipt.experts==ids.size() && receipt.copy_commands==ids.size() &&
                receipt.payload_bytes==ids.size()*stride &&
                receipt.host_staged_bytes==(host_usm ? receipt.payload_bytes : 0),
                "eager accepted transfer conservation");
#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
            if (deferred) {
                need(pending && slots.permanent_used() == 0, "deferred copy published before wait");
                if (cancel) throw Stop{}; // The checked lease retires accepted but unpublished work.
                pd::finish_prefill_fullfit_deferred(slots, *native, pending);
                need(!pending, "deferred publication did not consume the plan");
            }
#endif
            for (size_t rank=0;rank<ids.size();++rank) {
                const int e=ids[rank];const auto ticket=slots.begin(e);
                need(!ticket.upload && ticket.permanent && ticket.slot==int32_t(rank) &&
                    receipt.first_upload[size_t(e)],"eager first-reader mapping");
                need(cache.slot_of(0,e)<0,"eager mapping leaked to general decode cache");
                const auto* blob=reinterpret_cast<const uint32_t*>(bank.device_slot(ticket.slot));
                q.parallel_for(sycl::range<1>(stride/4),[=](sycl::id<1> at) {
                    const size_t i=at[0];
                    if (blob[i]!=value(e,i,generation))
                        sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,
                            sycl::memory_scope::device,sycl::access::address_space::global_space>(*status).fetch_or(1);
                });
            }
            q.memcpy(copied.data(),cache.device_slot(0),size_t(cache.bytes()));
            q.memcpy(&observed,status,4);
            if (cancel) throw Stop{}; // every source/destination owner still lives
            runtime->wait();++drains;lease.retire();
        } catch (const Stop&) {
            ++cancellations;
            if (deferred) {
                need(pending && slots.permanent_used() == 0, "cancelled deferred copy published slots");
                q.memcpy(copied.data(),cache.device_slot(0),size_t(cache.bytes())).wait_and_throw();
                observed=0;
            }
        }
        need(observed==0,"eager GPU consumer or checked cancellation");
        for (size_t rank=0;rank<ids.size();++rank) for (size_t i=0;i<stride/4;++i)
            need(copied[rank*stride/4+i]==value(ids[rank],i,generation),"eager full byte readback");
        for (size_t i=ids.size()*stride/4;i<copied.size();++i)
            need(copied[i]==Guard,"eager unused bank guard");
        for (int e=0;e<512;++e) for (size_t i=0;i<source_stride/4;++i)
            need(host[G+size_t(e)*source_stride/4+i]==value(e,i,generation),"eager immutable source");
        for (size_t i=0;i<G;++i)
            need(host[i]==Guard && host[host.size()-1-i]==Guard,"eager host edge guards");
        if (host_usm) {
            const auto* staged = staging.as<uint32_t>();
            for (int expert=0;expert<512;++expert) {
                const bool selected = std::binary_search(ids.begin(), ids.end(), expert);
                for (size_t i=0;i<source_stride/4;++i)
                    need(staged[size_t(expert)*source_stride/4+i]==
                         (selected && i<stride/4 ? value(expert,i,generation) : Guard),
                         "host USM selected bytes/padding");
            }
            for (size_t i=512*source_stride/4;i<staging.size()/4;++i)
                need(staged[i]==Guard,"host USM end guard");
        }
    }
    auto reject=[&](auto fn){bool caught=false;try{fn();}catch(const std::invalid_argument&){caught=true;}need(caught,"eager refusal absent");++rejects;};
    slots.reset();
    reject([&]{pd::stage_prefill_fullfit_eager(slots,bank,slab,512*source_stride,source_stride,ids,&q,
        {{bank.device_slot(0)+stride,64}});});
    need(slots.permanent_used()==0,"scratch overlap published an expert");
    reject([&]{pd::stage_prefill_fullfit_eager(slots,bank,slab,512*source_stride-1,source_stride,ids,&q,{});});
    pd::ExpertBankSlots partial(511);
    reject([&]{pd::stage_prefill_fullfit_eager(partial,bank,slab,512*source_stride,source_stride,ids,&q,{});});
    const auto existing=slots.begin(1);slots.queued(existing);
    reject([&]{pd::stage_prefill_fullfit_eager(slots,bank,slab,512*source_stride,source_stride,ids,&q,{});});
    need(drains==layers && cancellations==(cancel?layers:0),"eager drain count");
    std::cout<<"prefill_fullfit_eager PASS experts="<<experts<<" source_stride="<<source_stride
        <<" layers="<<layers<<" cancellations="<<cancellations<<" rejects="<<rejects<<"\n";
}

static void split_prefill_upload_case(size_t stride, bool coalesced, bool cancel,
                                      size_t bank_slots = pd::PrefillSplitExpertBatch::capacity_limit) {
    constexpr int32_t capacity = pd::PrefillSplitExpertBatch::capacity_limit;
    constexpr size_t source_experts = 48;
    constexpr std::array<std::pair<int32_t, int32_t>, 5> ranges{
        {{2, 18}, {18, 23}, {24, 25}, {31, 35}, {47, 48}}};
    constexpr size_t all_experts = 27;
    const size_t words = stride / sizeof(uint32_t);
    const size_t wanted = cancel ? size_t(capacity) : all_experts;
    std::array<int32_t, source_experts> counts{};
    std::vector<uint32_t> source(source_experts * words, Guard);
    for (const auto& [first, last] : ranges) {
        for (int32_t expert = first; expert < last; ++expert) {
            counts[size_t(expert)] = 1;
            for (size_t i = 0; i < words; ++i)
                source[size_t(expert) * words + i] = value(expert, i, 1);
        }
    }

    auto runtime = sb::runtime_for();
    auto& queue = runtime->compute();
    need(queue.is_in_order(), "split upload fixture requires the ordered compute queue");
    need(bank_slots >= size_t(capacity), "split upload bank is smaller than a batch");
    sb::Allocation bank(runtime, bank_slots * stride + 2 * G * sizeof(uint32_t), sb::MemoryKind::Device);
    sb::Allocation snapshots(runtime, wanted * stride, sb::MemoryKind::Device);
    auto* slots = reinterpret_cast<uint8_t*>(bank.as<uint32_t>() + G);
    std::vector<uint32_t> observed(wanted * words);
    std::array<uint32_t, 3 * G> guards;
    guards.fill(Guard);
    size_t readers = 0, commands = 0, groups = 0;
    unsigned drains = 0;
    try {
        pd::DraftUploadGuard lease([&] { runtime->wait(); ++drains; return true; },
            [] { sb::cleanup_fail_stop("split prefill expert upload fixture retirement"); });
        lease.arm();
        queue.memset(bank.data(), 0xa5, bank.size());
        for (const auto& [first, last] : ranges) {
            const auto batch = pd::PrefillSplitExpertBatch::make(counts, first, capacity, coalesced);
            need(batch.end() == last, "split upload grouped a hole or exceeded the capacity");
            need(batch.enqueue(slots, reinterpret_cast<const uint8_t*>(source.data()), stride, &queue) ==
                cudaSuccess, "split upload enqueue failed");
            // Submit each reader before reusing slot zero, with a checked drain at the end.
            queue.memcpy(snapshots.as<uint8_t>() + readers * stride, slots, size_t(batch.count()) * stride);
            readers += size_t(batch.count());
            commands += size_t(batch.copies());
            ++groups;
            if (cancel) break;
        }
        queue.memcpy(observed.data(), snapshots.data(), wanted * stride);
        queue.memcpy(guards.data(), bank.data(), G * sizeof(uint32_t));
        queue.memcpy(guards.data() + G, slots + capacity * stride, G * sizeof(uint32_t));
        if (bank_slots > size_t(capacity))
            queue.memcpy(guards.data() + 2 * G, slots + bank_slots * stride, G * sizeof(uint32_t));
        if (cancel) throw Stop{};
    } catch (const Stop&) {
        need(cancel, "unexpected cancellation");
    }
    need(drains == 1 && readers == wanted && groups == (cancel ? 1 : ranges.size()) &&
        commands == (coalesced ? groups : readers), "split upload submission or retirement count");
    need(std::all_of(guards.begin(), guards.end(), [](uint32_t word) { return word == Guard; }),
         "split upload overwrote a bank guard");
    size_t row = 0;
    for (const auto& [first, last] : ranges) {
        for (int32_t expert = first; expert < last; ++expert, ++row) {
            for (size_t i = 0; i < words; ++i)
                need(observed[row * words + i] == value(expert, i, 1), "split upload payload differs");
        }
        if (cancel) break;
    }
    std::cout << "split_prefill_upload_fixture PASS stride=" << stride << " coalesced=" << coalesced
              << " cancellation=" << cancel << " groups=" << groups << " experts=" << readers
              << " copy_commands=" << commands << " payload_bytes=" << readers * stride
              << " guards=PASS checked_drain=PASS\n";
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--split-upload-batched-cancel") {
        split_prefill_upload_case(2662400, false, true, 32);
        return 0;
    }
    if (argc == 2 && (std::string(argv[1]) == "--split-upload-smoke" ||
                      std::string(argv[1]) == "--split-upload-native-stride")) {
        const size_t stride = std::string(argv[1]) == "--split-upload-smoke" ? 4096 : 2662400;
        split_prefill_upload_case(stride, false, false);
        split_prefill_upload_case(stride, true, false);
        split_prefill_upload_case(stride, true, true);
        return 0;
    }
#if defined(STRATA_SYCL_PREFILL_NATIVE_COPY)
    if (argc == 2 && std::string(argv[1]) == "--rolling-upload-smoke") {
        for (auto exit : {RollingExit::read, RollingExit::cancel, RollingExit::exception})
            prefill_rolling_upload_case(exit);
        std::cout << "prefill_rolling_upload_fixture PASS prior_reader=checked next_reader=checked "
                     "cancel_and_post_submit_exception=checked private_guards=checked\n";
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--fullfit-host-stage-order-smoke") {
        for (auto stage_order : {pd::PrefillHostStageOrder::all_before_copy, pd::PrefillHostStageOrder::span_before_copy}) {
            const auto mode = FullfitCopyMode::native1_deferred;
            prefill_fullfit_eager_case(512,256,2,false,mode,stage_order);
            prefill_fullfit_eager_case(4,512,2,false,mode,stage_order);
            prefill_fullfit_eager_case(4,512,2,true,mode,stage_order);
        }
        std::cout<<"prefill_fullfit_host_stage_order_fixture PASS waits_retained=1\n";
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--fullfit-eager-schedule-smoke") {
        for (auto mode : {FullfitCopyMode::native1, FullfitCopyMode::native1_deferred}) {
            prefill_fullfit_eager_case(4,256,2,false,mode);
            prefill_fullfit_eager_case(4,512,2,false,mode);
            prefill_fullfit_eager_case(4,512,2,true,mode);
        }
        std::cout<<"prefill_fullfit_schedule_fixture PASS first_reader_and_cancellation=checked\n";
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--fullfit-eager-transport-smoke") {
        for (auto mode : {FullfitCopyMode::waited, FullfitCopyMode::native0, FullfitCopyMode::native1}) {
            prefill_fullfit_eager_case(4,256,2,false,mode);
            prefill_fullfit_eager_case(4,512,2,true,mode);
        }
        std::cout<<"prefill_fullfit_transport_fixture PASS sycl_wait_and_native_ordinals=checked\n";
        return 0;
    }
#endif
    if (argc==2 && std::string(argv[1])=="--fullfit-eager-host-usm-smoke") {
        prefill_fullfit_eager_case(4,256,2,false,FullfitCopyMode::staged);
        prefill_fullfit_eager_case(4,512,2,true,FullfitCopyMode::staged);
        std::cout<<"prefill_fullfit_host_usm_fixture PASS selected_bytes_and_guards=checked\n";
        std::cout<<"prefill_fullfit_eager_fixture PASS model=UNRUN physical262144_RESTORE=UNQUALIFIED\n";
        return 0;
    }
    if (argc==2 && (std::string(argv[1])=="--fullfit-eager-smoke" ||
                   std::string(argv[1])=="--fullfit-eager-validate")) {
        prefill_fullfit_eager_case(4,256,2,false);
        prefill_fullfit_eager_case(4,512,2,true);
        if (std::string(argv[1])=="--fullfit-eager-validate") {
            prefill_fullfit_eager_case(0,256,2,false);
            prefill_fullfit_eager_case(1,256,3,true);
            prefill_fullfit_eager_case(127,512,2,false);
            prefill_fullfit_eager_case(512,256,2,false);
        }
        std::cout<<"prefill_fullfit_eager_fixture PASS model=UNRUN physical262144_RESTORE=UNQUALIFIED\n";
        return 0;
    }
#if defined(STRATA_SYCL_EXPERT_UPLOAD_ATTRIBUTION)
    if(argc==2 && std::string(argv[1])=="--padding-guard-smoke") {
        bank_padding_guard_smoke();std::cout<<"expert_bank_fixture PASS model=UNRUN\n";return 0;
    }
    if(argc==3 && (std::string(argv[1])=="--staging-guard-copy-off" ||
                  std::string(argv[1])=="--staging-guard-device-off" ||
                  std::string(argv[1])=="--staging-guard-device-on")) {
        const int process=std::stoi(argv[2]);need(process>=0 && process<3,"guard process ordinal");
        const std::string mode=argv[1];
        staging_benchmark(process,true,mode=="--staging-guard-device-on",
                          mode!="--staging-guard-copy-off",10);
        std::cout<<"expert_bank_staging_benchmark PASS model=UNRUN\n";return 0;
    }
    if(argc==3 && (std::string(argv[1])=="--staging-attribution-off" ||
                  std::string(argv[1])=="--staging-attribution-on")) {
        const int process=std::stoi(argv[2]);need(process>=0 && process<3,"attribution process ordinal");
        staging_benchmark(process,true,std::string(argv[1])=="--staging-attribution-on");
        std::cout<<"expert_bank_staging_benchmark PASS model=UNRUN\n";return 0;
    }
#endif
    if (argc==3 && (std::string(argv[1])=="--staging-bench" || std::string(argv[1])=="--staging-custom-bench")) {
        const int process=std::stoi(argv[2]);need(process>=0 && process<3,"benchmark process ordinal");
        staging_benchmark(process,std::string(argv[1])=="--staging-custom-bench");
        std::cout<<"expert_bank_staging_benchmark PASS model=UNRUN\n";return 0;
    }
    need(argc == 2 && (std::string(argv[1]) == "--smoke" || std::string(argv[1]) == "--validate" ||
        std::string(argv[1]) == "--packed-smoke" || std::string(argv[1]) == "--packed-validate" ||
        std::string(argv[1]) == "--staging-smoke" || std::string(argv[1]) == "--staging-validate" ||
        std::string(argv[1]) == "--packed-custom-smoke" || std::string(argv[1]) == "--staging-custom-smoke" ||
        std::string(argv[1]) == "--staging-custom-validate"),
        "use --smoke|--validate|--packed-smoke|--packed-validate");
    if (std::string(argv[1]) == "--packed-custom-smoke") {
        run_private(4,512,10,{256,512,256},256,false,true,false,true);
        run_private(4,512,10,{256,512},256,true,false,false,true);
    } else if (std::string(argv[1]) == "--staging-custom-smoke") {
        run_private(4,512,10,{256,512,256},256,false,true,true,true);
        run_private(4,512,10,{256,512},256,true,false,true,true);
        staging_admissions();
    } else if (std::string(argv[1]) == "--staging-custom-validate") {
        run_private(384,512,512,{256,512,768,256},256,false,false,true,true);
        run_private(384,2662400,512,{1510400,2662400,2176000},2662400,false,true,true,true);
        run_private(384,512,512,{256,512},256,true,false,true,true);
    } else if (std::string(argv[1]) == "--staging-smoke") {
        run_private(4,512,10,{256,512,256},256,false,true,true);
        run_private(4,512,10,{256,512},256,true,false,true);
        run_private_enqueue_failure();
        staging_admissions();
    } else if (std::string(argv[1]) == "--staging-validate") {
        run_private(384,512,512,{256,512,768,256},256,false,false,true);
        run_private(384,2662400,512,{1510400,2662400,2176000},2662400,false,true,true);
        run_private(384,512,512,{256,512},256,true,false,true);
        run_private_enqueue_failure();
    } else if (std::string(argv[1]) == "--packed-smoke") {
        run_private(4,512,10,{256,512,256},256,false,true);
        run_private(4,512,10,{256,512},256,true);
        run_private_enqueue_failure();
    } else if (std::string(argv[1]) == "--packed-validate") {
        run_private(384,512,512,{256,512,768,256},256,false);
        run_private(384,2662400,512,{1510400,2662400,2176000},2662400,false,true);
        run_private(384,512,512,{256,512},256,true);
        run_private_enqueue_failure();
    } else
    if (std::string(argv[1]) == "--smoke") {
        run(4, 256, 6, 2, false);
        run(1, 256, 6, 1, false);
        run(4, 256, 6, 1, true);
        run(4, 512, 6, 2, false, 256);
        run(1, 512, 6, 1, false, 256);
        run(4, 512, 6, 1, true, 256);
    } else {
        run(383, 256, 512, 1, false);
        run(384, 256, 512, 2, false);
        run(512, 256, 512, 1, false);
        run(384, 2662400, 512, 1, false);
        run(384, 512, 512, 2, false, 256);
        run(384, 2662400, 512, 1, false, 1382400);
    }
    std::cout << "expert_bank_fixture PASS model=UNRUN physical262144_RESTORE=UNQUALIFIED\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "expert_bank_fixture failed: " << error.what() << '\n';
    return 1;
}

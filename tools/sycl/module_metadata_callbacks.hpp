// Diagnostic-only members of the pinned PTI ZeCollector.
// Read public Level Zero descriptor fields and return values in the live callbacks.
// Module IDs are local to one collector. Never query the driver from a callback.

struct StrataObservedModule {
  ze_module_handle_t handle = nullptr;
  unsigned id = 0;
};

std::mutex strata_module_mutex_;
StrataObservedModule strata_modules_[512]{};
unsigned strata_next_module_ = 0;
unsigned strata_module_records_ = 0;

bool StrataModuleRecord() {
  constexpr unsigned limit = 2048;
  if (strata_module_records_ >= limit) {
    if (strata_module_records_ == limit) {
      std::fprintf(stderr, "STRATA_PTI_MODULE invalid record_limit\n");
      ++strata_module_records_;
    }
    return false;
  }
  ++strata_module_records_;
  return true;
}

StrataObservedModule* StrataFindModule(ze_module_handle_t handle) {
  for (auto& slot : strata_modules_) {
    if (slot.handle == handle) return &slot;
  }
  return nullptr;
}

void StrataModuleCreated(ze_module_create_params_t* params, ze_result_t result,
                         uint64_t begin, uint64_t end) {
  std::lock_guard<std::mutex> lock(strata_module_mutex_);
  if (!StrataModuleRecord()) return;
  if (result != ZE_RESULT_SUCCESS || !params || !params->pdesc ||
      !*params->pdesc || !params->pphModule || !*params->pphModule ||
      !**params->pphModule) {
    std::fprintf(stderr, "STRATA_PTI_MODULE invalid create %u\n", static_cast<unsigned>(result));
    return;
  }
  const auto handle = **params->pphModule;
  auto* empty = StrataFindModule(nullptr);
  const auto& desc = **params->pdesc;
  if (!empty || StrataFindModule(handle) || desc.stype != ZE_STRUCTURE_TYPE_MODULE_DESC ||
      (desc.format != ZE_MODULE_FORMAT_IL_SPIRV && desc.format != ZE_MODULE_FORMAT_NATIVE) ||
      !desc.inputSize || end < begin) {
    std::fprintf(stderr, "STRATA_PTI_MODULE invalid create_metadata\n");
    return;
  }
  *empty = {handle, ++strata_next_module_};
  std::fprintf(stderr, "STRATA_PTI_MODULE create %u %u %llu %llu %u %zu\n",
               static_cast<unsigned>(utils::GetPid()), empty->id,
               static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end),
               static_cast<unsigned>(desc.format), desc.inputSize);
}

void StrataModuleDestroyed(ze_module_destroy_params_t* params, ze_result_t result) {
  std::lock_guard<std::mutex> lock(strata_module_mutex_);
  if (!StrataModuleRecord()) return;
  auto* slot = params && params->phModule && *params->phModule
                   ? StrataFindModule(*params->phModule)
                   : nullptr;
  if (result != ZE_RESULT_SUCCESS || !slot) {
    std::fprintf(stderr, "STRATA_PTI_MODULE invalid destroy\n");
    return;
  }
  std::fprintf(stderr, "STRATA_PTI_MODULE destroy %u %u\n",
               static_cast<unsigned>(utils::GetPid()), slot->id);
  *slot = {};
}

void StrataKernelCreated(ze_kernel_create_params_t* params, ze_result_t result) {
  std::lock_guard<std::mutex> lock(strata_module_mutex_);
  if (!StrataModuleRecord()) return;
  auto* slot = params && params->phModule && *params->phModule
                   ? StrataFindModule(*params->phModule)
                   : nullptr;
  const auto* desc = params && params->pdesc ? *params->pdesc : nullptr;
  if (result != ZE_RESULT_SUCCESS || !slot || !desc ||
      desc->stype != ZE_STRUCTURE_TYPE_KERNEL_DESC || !desc->pKernelName || !*desc->pKernelName) {
    std::fprintf(stderr, "STRATA_PTI_MODULE invalid kernel\n");
    return;
  }
  constexpr auto hex = "0123456789abcdef";
  constexpr size_t max_name = 512;
  char name[2 * max_name + 1];
  size_t length = 0;
  while (length < max_name && desc->pKernelName[length] != '\0') {
    const auto c = static_cast<unsigned char>(desc->pKernelName[length]);
    name[2 * length] = hex[c >> 4];
    name[2 * length + 1] = hex[c & 15];
    ++length;
  }
  name[2 * length] = '\0';
  std::fprintf(stderr, "STRATA_PTI_MODULE kernel %u %u %u %s\n",
               static_cast<unsigned>(utils::GetPid()), slot->id,
               static_cast<unsigned>(length == max_name), name);
}

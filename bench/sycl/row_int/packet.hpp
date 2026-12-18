// Read the offline evaluator's reference and independently decode every strip.
struct Packet {
    std::ifstream file;
    explicit Packet(const char* path) : file(path,std::ios::binary) {
        if(!file) throw std::runtime_error("packet open");
    }
    template<class T> void read(Vec<T>& values) {
        if(!file.read(reinterpret_cast<char*>(values.data()),values.size()*sizeof(T)))
            throw std::runtime_error("short packet");
    }
    template<class T> void equal(const Vec<T>& values,const char* stage) {
        Vec<T> ref(values.size());
        read(ref);
        for(size_t i=0;i<ref.size();++i) {
            if(std::memcmp(&ref[i],&values[i],sizeof(T))) {
                std::fprintf(stderr,"%s %zu expected %.12g got %.12g\n",stage,i,double(ref[i]),double(values[i]));
                throw std::runtime_error("offline reference mismatch");
            }
        }
    }
    void end() {
        if(file.peek()!=std::char_traits<char>::eof() || file.bad())
            throw std::runtime_error("packet end");
    }
};

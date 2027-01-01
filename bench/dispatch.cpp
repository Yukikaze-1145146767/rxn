// Isolate scheduling and join from arithmetic, using the production dispatcher.
#include "internal.hpp"
#include <array>
#include <cstdio>

int main() {
    rxn::detail::Pool pool({2,64,1u<<20,true});
    rxn::Workspace ws(4096);
    using Clock = std::chrono::steady_clock;
    std::array<double,21> batches;
    for (auto& ns : batches) {
        auto start = Clock::now();
        for (int i = 0; i < 128; ++i) {
            rxn::detail::Call call(pool,ws,{},{});
            if (call.run(2, [](size_t) { return true; }) != rxn::Status::Ok) return 1;
        }
        ns = std::chrono::duration<double,std::nano>(Clock::now()-start).count()/128;
    }
    std::sort(batches.begin(),batches.end());
    std::printf("two_ranges_ns,%.2f,%.2f,%.2f\n", batches[10],batches[5],batches[15]);
}

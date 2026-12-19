#pragma once
// ============================================================================
// Platform abstraction layer (PAL) — see docs/PORTING_APPLE_M4.md, Phase 1.
// Everything OS-specific that is not SIMD lives here: direct (uncached) I/O,
// page hints, heap trimming, process / system memory telemetry, thermal and
// compute-thread QoS.  Linux keeps its original behaviour bit-for-bit.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__linux__)
#  define DEE_OS_LINUX 1
#  define DEE_HAS_IO_URING 1
#  include <fstream>
#  include <sstream>
#  if defined(__GLIBC__)
#    include <malloc.h>
#  endif
#elif defined(__APPLE__)
#  define DEE_OS_DARWIN 1
#  define DEE_HAS_IO_URING 0
#  include <mach/mach.h>
#  include <malloc/malloc.h>
#  include <pthread.h>
#  include <pthread/qos.h>
#  include <sys/sysctl.h>
// <sys/param.h> (via mach/sysctl) defines NGROUPS, which collides with model
// geometry fields of the same name (e.g. Qwen4 DFlash2 NGROUPS).
#  ifdef NGROUPS
#    undef NGROUPS
#  endif
#else
#  error "dynamic-engram-engine: unsupported OS (need Linux or macOS)"
#endif

#ifndef MAP_POPULATE
#  define MAP_POPULATE 0
#endif

namespace n100::platform {

// Open a file for page-cache-bypassing reads (cold experts, engram rows).
// Linux: O_DIRECT (callers keep 4 KiB alignment).  macOS: F_NOCACHE, which is a
// hint without alignment requirements; aligned requests are still fastest.
inline int open_direct_ro(const char *path) noexcept {
#if DEE_OS_LINUX
    return ::open(path, O_RDONLY | O_DIRECT);
#else
    const int fd = ::open(path, O_RDONLY);
    if (fd >= 0) (void)::fcntl(fd, F_NOCACHE, 1);
    return fd;
#endif
}
inline int open_direct_ro(const std::string &path) noexcept { return open_direct_ro(path.c_str()); }

// Drop a written range from the page cache.
inline void drop_page_cache(int fd, off_t off, off_t len) noexcept {
#if DEE_OS_LINUX
    (void)::posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED);
#else
    (void)off; (void)len;
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
}

// Ask for transparent huge pages (Linux THP=[madvise]); no-op on macOS arm64.
inline void hint_hugepage(void *p, std::size_t len) noexcept {
#if DEE_OS_LINUX
    (void)::madvise(p, len, MADV_HUGEPAGE);
#else
    (void)p; (void)len;
#endif
}

// Return freed heap pages to the OS after large transient allocations.
inline void release_free_heap() noexcept {
#if DEE_OS_LINUX
#  if defined(__GLIBC__)
    ::malloc_trim(0);
#  endif
#else
    (void)::malloc_zone_pressure_relief(nullptr, 0);
#endif
}

inline std::size_t page_size() noexcept {
    static const std::size_t ps = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    return ps;
}

// ---------------------------------------------------------------------------
// Memory telemetry (MiB).  On macOS "RSS" is phys_footprint — the number
// Activity Monitor and the jetsam/OOM logic use — not resident_size.
// ---------------------------------------------------------------------------
#if DEE_OS_LINUX
inline double read_proc_status_kib_(const char *key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    const std::string k(key);
    while (std::getline(f, line)) {
        if (line.rfind(k, 0) == 0) {
            std::istringstream iss(line.substr(k.size()));
            double kb = 0.0;
            if (iss >> kb) return kb;
        }
    }
    return 0.0;
}
#endif

inline double process_rss_mib() {
#if DEE_OS_LINUX
    return read_proc_status_kib_("VmRSS:") / 1024.0;
#else
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0.0;
    return static_cast<double>(info.phys_footprint) / (1024.0 * 1024.0);
#endif
}

// Per-process swap is only reported by Linux; on macOS we report the process'
// compressed + swapped-out footprint, which is the analogous pressure signal.
inline double process_swap_mib() {
#if DEE_OS_LINUX
    return read_proc_status_kib_("VmSwap:") / 1024.0;
#else
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0.0;
    return static_cast<double>(info.compressed) / (1024.0 * 1024.0);
#endif
}

inline double system_total_mib() {
#if DEE_OS_LINUX
    return static_cast<double>(::sysconf(_SC_PHYS_PAGES)) * static_cast<double>(page_size()) / (1024.0 * 1024.0);
#else
    uint64_t bytes = 0;
    std::size_t len = sizeof(bytes);
    if (::sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) != 0) return 0.0;
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
#endif
}

// Memory a new allocation can take without pushing the system into swap.
inline double system_available_mib() {
#if DEE_OS_LINUX
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            double kb = 0.0;
            if (std::sscanf(line.c_str(), "MemAvailable: %lf kB", &kb) == 1) return kb / 1024.0;
        }
    }
    return 0.0;
#else
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &count) != KERN_SUCCESS) return 0.0;
    vm_size_t ps = 0;
    host_page_size(mach_host_self(), &ps);
    const double pages = static_cast<double>(vs.free_count) + static_cast<double>(vs.inactive_count) +
                         static_cast<double>(vs.purgeable_count) + static_cast<double>(vs.speculative_count);
    return pages * static_cast<double>(ps) / (1024.0 * 1024.0);
#endif
}

// Hottest thermal sensor in °C, or -1 when unavailable (macOS exposes no
// unprivileged sensor API; use `sudo powermetrics --samplers smc` instead).
inline double max_cpu_temp_c() {
#if DEE_OS_LINUX
    double best = -1.0;
    for (int z = 0; z < 6; ++z) {
        char p[64];
        std::snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/temp", z);
        std::ifstream f(p);
        double t = -1.0;
        if (f >> t && t > best) best = t;
    }
    return best > 0.0 ? (best / 1000.0) : -1.0;
#else
    return -1.0;
#endif
}

// Number of performance cores (Apple P-cores; all online CPUs elsewhere).
inline int performance_core_count() {
#if DEE_OS_DARWIN
    int n = 0;
    std::size_t len = sizeof(n);
    if (::sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, nullptr, 0) == 0 && n > 0) return n;
#endif
    const long n2 = ::sysconf(_SC_NPROCESSORS_ONLN);
    return n2 > 0 ? static_cast<int>(n2) : 4;
}

// Mark the calling thread as latency-critical compute so macOS schedules it on
// P-cores (macOS has no CPU affinity API).  No-op on Linux.
inline void set_compute_thread_qos() noexcept {
#if DEE_OS_DARWIN
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

} // namespace n100::platform

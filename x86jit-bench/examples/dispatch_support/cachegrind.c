/* Valgrind manual §5.7: instrument only the warmed execution region. */
#include <valgrind/cachegrind.h>

void bench_cachegrind_start(void) { CACHEGRIND_START_INSTRUMENTATION; }
void bench_cachegrind_stop(void) { CACHEGRIND_STOP_INSTRUMENTATION; }

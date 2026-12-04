// Linked into test executables that request impossible allocations on
// purpose (out-of-memory paths): under AddressSanitizer and ThreadSanitizer
// such requests abort unless the allocator may return NULL, which is what the
// code under test expects from operator new(nothrow) and the host allocator.
#if defined(__SANITIZE_ADDRESS__)
#define BABE_KV_TEST_ASAN 1
#endif
#if defined(__SANITIZE_THREAD__)
#define BABE_KV_TEST_TSAN 1
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BABE_KV_TEST_ASAN 1
#endif
#if __has_feature(thread_sanitizer)
#define BABE_KV_TEST_TSAN 1
#endif
#endif

#ifdef BABE_KV_TEST_ASAN
// NOLINTNEXTLINE(bugprone-reserved-identifier): the sanitizer runtime's hook name
extern "C" __attribute__((visibility("default"), used)) const char* __asan_default_options() {
  return "allocator_may_return_null=1";
}
#endif

#ifdef BABE_KV_TEST_TSAN
// NOLINTNEXTLINE(bugprone-reserved-identifier): the sanitizer runtime's hook name
extern "C" __attribute__((visibility("default"), used)) const char* __tsan_default_options() {
  return "allocator_may_return_null=1";
}
#endif

#ifndef INFINI_RT_TEST_HELPER_H_
#define INFINI_RT_TEST_HELPER_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace infini::rt::test {

// Keep the timeout policy at each call site. SDK callbacks may only signal a
// timeout, while the test thread can fail immediately.
inline bool WaitForFlag(const std::atomic<bool>& flag, bool value,
                        std::chrono::milliseconds timeout,
                        std::chrono::milliseconds pause = {}) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (flag.load() != value) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    if (pause.count())
      std::this_thread::sleep_for(pause);
    else
      std::this_thread::yield();
  }
  return true;
}

// Negative tests must distinguish rejected input from a backend failure.
template <class Error>
inline constexpr auto ExpectThrows = [](auto&& operation) {
  try {
    operation();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("expected an exception");
};

// Report the actual expression at its call site, including in Release builds.
// Variadic arguments allow template and initializer-list commas.
#define RT_EXPECT(ctx, ...) \
  (ctx)->ExpectAt((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)

class TestContext {
 public:
  bool ExpectAt(bool condition, const char* expression, const char* file,
                int line) {
    if (!condition) {
      std::cerr << file << ":" << line << " failed " << expression << std::endl;
      failed_ = true;
    }
    return condition;
  }

  bool Expect(bool condition, std::string_view message) {
    if (condition) {
      return true;
    }

    std::cerr << message << std::endl;
    failed_ = true;
    return false;
  }

  template <typename Lhs, typename Rhs>
  bool ExpectEqual(const Lhs& lhs, const Rhs& rhs, std::string_view message) {
    return Expect(lhs == rhs, message);
  }

  int ExitCode() const { return failed_ ? 1 : 0; }

 private:
  bool failed_{false};
};

}  // namespace infini::rt::test

#endif

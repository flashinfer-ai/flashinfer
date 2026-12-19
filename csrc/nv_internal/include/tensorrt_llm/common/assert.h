/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <string>

#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/stringUtils.h"
#include "tensorrt_llm/common/tllmException.h"

TRTLLM_NAMESPACE_BEGIN

namespace common {
[[noreturn]] inline void throwRuntimeError(char const* const file, int const line,
                                           std::string const& info = "") {
  throw TllmException(file, line,
                      fmtstr("[TensorRT-LLM][ERROR] Assertion failed: %s", info.c_str()).c_str());
}

}  // namespace common

TRTLLM_NAMESPACE_END

class DebugConfig {
 public:
  static bool isCheckDebugEnabled();
};

#if defined(_WIN32)
// __assume is not a likelihood hint: failed checks must remain reachable.
#define TLLM_LIKELY(x) (x)
#define TLLM_UNLIKELY(x) (x)

#define TLLM_CHECK(val)                                                  \
  do {                                                                   \
    if (static_cast<bool>(val)) [[likely]] {                             \
    } else [[unlikely]] {                                                \
      tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__, #val); \
    }                                                                    \
  } while (0)

#define TLLM_CHECK_WITH_INFO(val, info, ...)                                                      \
  do {                                                                                            \
    if (static_cast<bool>(val)) [[likely]] {                                                      \
    } else [[unlikely]] {                                                                         \
      tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__,                                 \
                                              tensorrt_llm::common::fmtstr(info, ##__VA_ARGS__)); \
    }                                                                                             \
  } while (0)

#define TLLM_CHECK_DEBUG(val)                              \
  do {                                                     \
    if (DebugConfig::isCheckDebugEnabled()) [[unlikely]] { \
      TLLM_CHECK(val);                                     \
    }                                                      \
  } while (0)

#define TLLM_CHECK_DEBUG_WITH_INFO(val, info, ...)         \
  do {                                                     \
    if (DebugConfig::isCheckDebugEnabled()) [[unlikely]] { \
      TLLM_CHECK_WITH_INFO(val, info, ##__VA_ARGS__);      \
    }                                                      \
  } while (0)

#else
#define TLLM_LIKELY(x) __builtin_expect((x), 1)
#define TLLM_UNLIKELY(x) __builtin_expect((x), 0)

#define TLLM_CHECK(val)                                                              \
  do {                                                                               \
    TLLM_LIKELY(static_cast<bool>(val))                                              \
    ? ((void)0) : tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__, #val); \
  } while (0)

#define TLLM_CHECK_WITH_INFO(val, info, ...)                                                      \
  do {                                                                                            \
    TLLM_LIKELY(static_cast<bool>(val))                                                           \
    ? ((void)0)                                                                                   \
    : tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__,                                 \
                                              tensorrt_llm::common::fmtstr(info, ##__VA_ARGS__)); \
  } while (0)

#define TLLM_CHECK_DEBUG(val)                                                          \
  do {                                                                                 \
    if (TLLM_UNLIKELY(DebugConfig::isCheckDebugEnabled())) {                           \
      TLLM_LIKELY(static_cast<bool>(val))                                              \
      ? ((void)0) : tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__, #val); \
    }                                                                                  \
  } while (0)

#define TLLM_CHECK_DEBUG_WITH_INFO(val, info, ...)                                  \
  do {                                                                              \
    if (TLLM_UNLIKELY(DebugConfig::isCheckDebugEnabled())) {                        \
      TLLM_LIKELY(static_cast<bool>(val))                                           \
      ? ((void)0)                                                                   \
      : tensorrt_llm::common::throwRuntimeError(                                    \
            __FILE__, __LINE__, tensorrt_llm::common::fmtstr(info, ##__VA_ARGS__)); \
    }                                                                               \
  } while (0)

#endif

#define TLLM_THROW(...)                    \
  do {                                     \
    throw NEW_TLLM_EXCEPTION(__VA_ARGS__); \
  } while (0)

#define TLLM_WRAP(ex)                                                                          \
  NEW_TLLM_EXCEPTION("%s: %s",                                                                 \
                     tensorrt_llm::common::TllmException::demangle(typeid(ex).name()).c_str(), \
                     ex.what())

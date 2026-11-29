/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <nanobind/nanobind.h>
namespace nb = nanobind;

namespace tensorrt_llm::nanobind::engine_service
{

// Rank 0's Engine service (tensorrt_llm/contracts/engine/v1/engine.proto) over gRPC. gRPC's own
// threads serve every call without the GIL: Submit and Cancel are acknowledged as they arrive and
// queued for Python in order, Steps streams send the frames Python publishes into their lanes,
// and Hello and Control wait for Python's reply.
void initBindings(nb::module_& m);

} // namespace tensorrt_llm::nanobind::engine_service

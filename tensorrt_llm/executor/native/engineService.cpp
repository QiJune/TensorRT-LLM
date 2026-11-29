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

#include "engineService.h"

#include "engine/v1/engine.pb.h"

#include <grpc/slice.h>
#include <grpcpp/generic/callback_generic_service.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/support/byte_buffer.h>
#include <grpcpp/support/slice.h>
#include <grpcpp/support/status.h>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorrt_llm::nanobind::engine_service
{
namespace
{

namespace pb = trtllm::engine::v1;
using grpc::ByteBuffer;
using grpc::Status;
using grpc::StatusCode;

constexpr std::string_view kServicePrefix = "/trtllm.engine.v1.Engine/";

// What take() hands Python: a submitted frame or a batch of cancellations.
enum IntakeKind : int
{
    kSubmit = 0,
    kCancel = 1,
};

// ── bytes ──

std::string toString(ByteBuffer const& buffer)
{
    std::string out;
    std::vector<grpc::Slice> slices;
    if (!buffer.Dump(&slices).ok())
    {
        return out;
    }
    out.reserve(buffer.Length());
    for (auto const& slice : slices)
    {
        out.append(reinterpret_cast<char const*>(slice.begin()), slice.size());
    }
    return out;
}

ByteBuffer toBuffer(std::string_view data)
{
    grpc::Slice slice = data.empty() ? grpc::Slice() : grpc::Slice(data.data(), data.size());
    return ByteBuffer(&slice, 1);
}

size_t varintSize(uint64_t value)
{
    size_t size = 1;
    while (value > 0x7F)
    {
        value >>= 7;
        ++size;
    }
    return size;
}

char* putVarint(char* out, uint64_t value)
{
    while (value > 0x7F)
    {
        *out++ = static_cast<char>((value & 0x7F) | 0x80);
        value >>= 7;
    }
    *out++ = static_cast<char>(value);
    return out;
}

// A length-delimited field: its key, its length and its payload.
char* putField(char* out, uint32_t number, std::string_view payload)
{
    out = putVarint(out, (number << 3) | 2);
    out = putVarint(out, payload.size());
    std::memcpy(out, payload.data(), payload.size());
    return out + payload.size();
}

size_t fieldSize(uint32_t number, size_t size)
{
    return varintSize((number << 3) | 2) + varintSize(size) + size;
}

// engine.proto's StepFrame of a StepOutput and its buffers, written once into one slice.
ByteBuffer stepFrame(std::string_view output, std::vector<std::string_view> const& buffers)
{
    size_t size = fieldSize(1, output.size());
    for (auto const& buffer : buffers)
    {
        size += fieldSize(2, buffer.size());
    }
    grpc_slice slice = grpc_slice_malloc(size);
    char* out = reinterpret_cast<char*>(GRPC_SLICE_START_PTR(slice));
    out = putField(out, 1, output);
    for (auto const& buffer : buffers)
    {
        out = putField(out, 2, buffer);
    }
    grpc::Slice owned(slice, grpc::Slice::STEAL_REF);
    return ByteBuffer(&owned, 1);
}

// Reads protobuf's wire format: keys, varints, fixed64s and length-delimited payloads.
class WireReader
{
public:
    explicit WireReader(std::string_view data)
        : mPos(data.data())
        , mEnd(data.data() + data.size())
    {
    }

    [[nodiscard]] bool atEnd() const
    {
        return mPos == mEnd;
    }

    bool varint(uint64_t& value)
    {
        value = 0;
        for (int shift = 0; shift < 64; shift += 7)
        {
            if (mPos == mEnd)
            {
                return false;
            }
            auto const byte = static_cast<uint8_t>(*mPos++);
            value |= static_cast<uint64_t>(byte & 0x7F) << shift;
            if (byte < 0x80)
            {
                return true;
            }
        }
        return false;
    }

    bool fixed64(uint64_t& value)
    {
        if (mEnd - mPos < 8)
        {
            return false;
        }
        value = 0;
        for (int i = 7; i >= 0; --i)
        {
            value = (value << 8) | static_cast<uint8_t>(mPos[i]);
        }
        mPos += 8;
        return true;
    }

    bool bytes(std::string_view& value)
    {
        uint64_t size = 0;
        if (!varint(size) || size > static_cast<uint64_t>(mEnd - mPos))
        {
            return false;
        }
        value = std::string_view(mPos, size);
        mPos += size;
        return true;
    }

    // Skips a field whose key was read; false for a group or a field longer than the data.
    bool skip(uint64_t wireType)
    {
        uint64_t ignored = 0;
        std::string_view payload;
        switch (wireType)
        {
        case 0: return varint(ignored);
        case 1: return fixed64(ignored);
        case 2: return bytes(payload);
        case 5:
            if (mEnd - mPos < 4)
            {
                return false;
            }
            mPos += 4;
            return true;
        default: return false;
        }
    }

private:
    char const* mPos;
    char const* mEnd;
};

// A submitted frame as Python takes it: its SubmitBatch (the frame's field 1 payloads, joined:
// merged frames concatenate their batches), its pickled objects and its requests' handles.
struct Intake
{
    IntakeKind kind;
    std::string data;
    std::vector<std::string> objects;
    std::vector<uint64_t> handles;
};

// The handles of a SubmitBatch's requests (Request.handle, field 1); an error when it cannot be read.
std::optional<std::string> readHandles(std::string_view batch, std::vector<uint64_t>& handles)
{
    WireReader reader(batch);
    while (!reader.atEnd())
    {
        uint64_t key = 0;
        if (!reader.varint(key))
        {
            return "cannot read the request: a SubmitBatch that ends inside a key";
        }
        if (key != ((1 << 3) | 2))
        {
            if (!reader.skip(key & 7))
            {
                return "cannot read the request: a SubmitBatch shorter than its fields";
            }
            continue;
        }
        std::string_view request;
        if (!reader.bytes(request))
        {
            return "cannot read the request: a SubmitBatch shorter than its requests";
        }
        WireReader fields(request);
        uint64_t handle = 0;
        while (!fields.atEnd())
        {
            uint64_t field = 0;
            if (!fields.varint(field))
            {
                return "cannot read the request: a Request that ends inside a key";
            }
            if (field == ((1 << 3) | 1))
            {
                if (!fields.fixed64(handle))
                {
                    return "cannot read the request: a Request shorter than its handle";
                }
            }
            else if (!fields.skip(field & 7))
            {
                return "cannot read the request: a Request shorter than its fields";
            }
        }
        handles.push_back(handle);
    }
    return std::nullopt;
}

// Reads a SubmitFrame into ``out``; an error when it cannot be read.
std::optional<std::string> readSubmitFrame(std::string_view data, Intake& out)
{
    WireReader reader(data);
    std::vector<std::string_view> batches;
    while (!reader.atEnd())
    {
        uint64_t key = 0;
        if (!reader.varint(key))
        {
            return "cannot read the frame: it ends inside a key";
        }
        if ((key & 7) != 2)
        {
            if (!reader.skip(key & 7))
            {
                return "cannot read the frame: it is shorter than its fields";
            }
            continue;
        }
        std::string_view payload;
        if (!reader.bytes(payload))
        {
            return "cannot read the frame: it is shorter than its fields";
        }
        if ((key >> 3) == 1)
        {
            batches.push_back(payload);
        }
        else if ((key >> 3) == 2)
        {
            out.objects.emplace_back(payload);
        }
    }
    for (auto const& batch : batches)
    {
        out.data.append(batch);
        if (auto error = readHandles(batch, out.handles))
        {
            return error;
        }
    }
    return std::nullopt;
}

class StepsReactor;
class EventsReactor;
class CallReactor;

// A Hello or Control call waiting for Python.
struct PendingCall
{
    uint64_t id;
    std::string method;
    std::string request;
};

// One lane of rows: the frames Python publishes into it, for the one Steps stream that reads it.
struct Lane
{
    std::deque<ByteBuffer> frames;
    StepsReactor* reader = nullptr;
};

// What the service shares with its reactors, under ``mutex``.
struct State
{
    State(int numLanes, bool postprocess)
        : lanes(numLanes)
        , postprocess(postprocess)
    {
    }

    std::mutex mutex;
    std::condition_variable intakeReady;
    std::condition_variable callReady;
    std::condition_variable readerGone;

    std::deque<Intake> intake;
    uint64_t received = 0; // submitted frames and cancellation batches queued so far

    std::deque<PendingCall> calls;
    std::unordered_map<uint64_t, CallReactor*> unanswered;
    uint64_t nextCallId = 1;

    std::vector<Lane> lanes;
    std::vector<EventsReactor*> eventStreams;
    std::optional<ByteBuffer> fatal;

    bool const postprocess;
    bool closing = false; // the streams end once their frames are sent
    bool stopped = false; // Python's waits return
};

// A reactor whose Finish is called once, and never while a write is in flight. Its flags are
// under State::mutex; the actions they decide run after the lock is released.
class StreamReactor : public grpc::ServerGenericBidiReactor
{
public:
    enum class Action
    {
        kNone,
        kWrite,
        kFinishOk,
        kFinishCancelled,
    };

    explicit StreamReactor(std::shared_ptr<State> state)
        : mState(std::move(state))
    {
    }

    void OnDone() override
    {
        delete this;
    }

    void act(Action action)
    {
        switch (action)
        {
        case Action::kNone: break;
        case Action::kWrite: StartWrite(&mFrame); break;
        case Action::kFinishOk: Finish(Status::OK); break;
        case Action::kFinishCancelled: Finish(Status(StatusCode::CANCELLED, "the stream was cancelled")); break;
        }
    }

    // Under the lock: finish this stream, if no write is in flight and it is not finished.
    Action finishLocked(Action finish)
    {
        if (mFinished || mWriting)
        {
            return Action::kNone;
        }
        mFinished = true;
        return finish;
    }

    // Under the lock: write ``frame``; the caller has seen that no write is in flight.
    Action writeLocked(ByteBuffer frame)
    {
        mFrame = std::move(frame);
        mWriting = true;
        return Action::kWrite;
    }

protected:
    std::shared_ptr<State> mState;
    ByteBuffer mRequest;
    ByteBuffer mFrame;
    bool mWriting = false;
    bool mFinished = false;
    bool mCancelled = false;
};

// Steps: the frames of one lane, in the order Python publishes them.
class StepsReactor final : public StreamReactor
{
public:
    explicit StepsReactor(std::shared_ptr<State> state)
        : StreamReactor(std::move(state))
    {
        StartRead(&mRequest);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "no StepsRequest"));
            return;
        }
        pb::StepsRequest request;
        if (!request.ParseFromString(toString(mRequest)))
        {
            Finish(Status(StatusCode::INVALID_ARGUMENT, "cannot read the StepsRequest"));
            return;
        }
        auto const numLanes = static_cast<uint32_t>(mState->lanes.size());
        if (request.has_source() && request.source() != 0)
        {
            Finish(Status(StatusCode::INVALID_ARGUMENT, "rank 0 has one output source, 0"));
            return;
        }
        uint32_t lane = 0;
        if (mState->postprocess)
        {
            if (request.partitions() != numLanes || request.has_frontend_id())
            {
                auto const n = std::to_string(numLanes);
                Finish(Status(StatusCode::INVALID_ARGUMENT,
                    "rank 0 sends its rows to " + n + " postprocess workers: a stream asks for partitions=" + n
                        + " and no frontend_id"));
                return;
            }
            lane = request.partition();
        }
        else
        {
            if (request.partitions() != 0)
            {
                Finish(Status(StatusCode::INVALID_ARGUMENT, "rank 0 has no postprocess workers to partition"));
                return;
            }
            lane = request.frontend_id();
        }
        if (lane >= numLanes)
        {
            Finish(Status(StatusCode::INVALID_ARGUMENT,
                "rank 0 has " + std::to_string(numLanes) + " lanes, not " + std::to_string(lane + 1)));
            return;
        }
        Action action = Action::kNone;
        bool taken = false;
        {
            std::lock_guard lock(mState->mutex);
            Lane& l = mState->lanes[lane];
            if (l.reader != nullptr)
            {
                taken = true;
            }
            else
            {
                l.reader = this;
                mLane = static_cast<int>(lane);
                action = nextLocked();
            }
        }
        if (taken)
        {
            Finish(Status(StatusCode::ALREADY_EXISTS, "another stream reads lane " + std::to_string(lane)));
            return;
        }
        act(action);
    }

    void OnWriteDone(bool ok) override
    {
        Action action = Action::kNone;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            mFrame.Clear();
            if (!ok)
            {
                mCancelled = true;
            }
            action = nextLocked();
        }
        act(action);
    }

    void OnCancel() override
    {
        Action action = Action::kNone;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (mLane >= 0)
            {
                action = nextLocked();
            }
        }
        act(action);
    }

    // Under the lock: what this stream does next on its lane.
    Action nextLocked()
    {
        if (mFinished || mWriting)
        {
            return Action::kNone;
        }
        Lane& lane = mState->lanes[mLane];
        if (mCancelled)
        {
            detachLocked(lane);
            return finishLocked(Action::kFinishCancelled);
        }
        if (!lane.frames.empty())
        {
            ByteBuffer frame = std::move(lane.frames.front());
            lane.frames.pop_front();
            return writeLocked(std::move(frame));
        }
        if (mState->closing)
        {
            detachLocked(lane);
            return finishLocked(Action::kFinishOk);
        }
        return Action::kNone;
    }

private:
    void detachLocked(Lane& lane)
    {
        if (lane.reader == this)
        {
            lane.reader = nullptr;
            mState->readerGone.notify_all();
        }
    }

    int mLane = -1;
};

// Events: the fatal error, once there is one, until the service stops.
class EventsReactor final : public StreamReactor
{
public:
    explicit EventsReactor(std::shared_ptr<State> state)
        : StreamReactor(std::move(state))
    {
        StartRead(&mRequest);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "no EventsRequest"));
            return;
        }
        Action action = Action::kNone;
        {
            std::lock_guard lock(mState->mutex);
            mRegistered = true;
            mState->eventStreams.push_back(this);
            action = nextLocked();
        }
        act(action);
    }

    void OnWriteDone(bool ok) override
    {
        Action action = Action::kNone;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            mFrame.Clear();
            if (!ok)
            {
                mCancelled = true;
            }
            action = nextLocked();
        }
        act(action);
    }

    void OnCancel() override
    {
        Action action = Action::kNone;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (mRegistered)
            {
                action = nextLocked();
            }
        }
        act(action);
    }

    // Under the lock: send the fatal error once, and end with the service or the caller.
    Action nextLocked()
    {
        if (mFinished || mWriting)
        {
            return Action::kNone;
        }
        if (mCancelled || mState->closing)
        {
            unregisterLocked();
            return finishLocked(mCancelled ? Action::kFinishCancelled : Action::kFinishOk);
        }
        if (mState->fatal && !mSentFatal)
        {
            mSentFatal = true;
            return writeLocked(*mState->fatal);
        }
        return Action::kNone;
    }

private:
    void unregisterLocked()
    {
        auto& streams = mState->eventStreams;
        streams.erase(std::remove(streams.begin(), streams.end(), this), streams.end());
    }

    bool mRegistered = false;
    bool mSentFatal = false;
};

// Submit and Cancel: acknowledged as they arrive, and queued for Python in that order.
class IntakeReactor final : public grpc::ServerGenericBidiReactor
{
public:
    IntakeReactor(std::shared_ptr<State> state, IntakeKind kind)
        : mState(std::move(state))
        , mKind(kind)
    {
        StartRead(&mRequest);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "no request"));
            return;
        }
        Intake item{mKind, {}, {}, {}};
        if (mKind == kSubmit)
        {
            if (auto error = readSubmitFrame(toString(mRequest), item))
            {
                Finish(Status(StatusCode::INVALID_ARGUMENT, *error));
                return;
            }
        }
        else
        {
            item.data = toString(mRequest);
        }
        bool stopped = false;
        {
            std::lock_guard lock(mState->mutex);
            stopped = mState->stopped;
            if (!stopped)
            {
                mState->intake.push_back(std::move(item));
                ++mState->received;
                mState->intakeReady.notify_one();
            }
        }
        if (stopped)
        {
            Finish(Status(StatusCode::UNAVAILABLE, "the engine is stopping"));
            return;
        }
        // SubmitAck and Ack, both empty
        mReply = toBuffer(std::string_view());
        StartWriteAndFinish(&mReply, grpc::WriteOptions(), Status::OK);
    }

    void OnDone() override
    {
        delete this;
    }

private:
    std::shared_ptr<State> mState;
    IntakeKind const mKind;
    ByteBuffer mRequest;
    ByteBuffer mReply;
};

// Hello and Control: answered by Python.
class CallReactor final : public grpc::ServerGenericBidiReactor
{
public:
    CallReactor(std::shared_ptr<State> state, std::string method)
        : mState(std::move(state))
        , mMethod(std::move(method))
    {
        StartRead(&mRequest);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "no request"));
            return;
        }
        bool stopped = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped)
            {
                stopped = true;
            }
            else
            {
                mId = mState->nextCallId++;
                mState->unanswered.emplace(mId, this);
                mState->calls.push_back(PendingCall{mId, mMethod, toString(mRequest)});
                mState->callReady.notify_one();
            }
        }
        if (stopped)
        {
            Finish(Status(StatusCode::UNAVAILABLE, "the engine is stopping"));
        }
    }

    void OnCancel() override
    {
        bool owned = false;
        {
            std::lock_guard lock(mState->mutex);
            owned = mId != 0 && mState->unanswered.erase(mId) > 0;
        }
        if (owned)
        {
            Finish(Status(StatusCode::CANCELLED, "the call was cancelled"));
        }
    }

    void OnDone() override
    {
        delete this;
    }

    // Once the call is out of State::unanswered, by its one owner.
    void reply(std::string_view data)
    {
        mReply = toBuffer(data);
        StartWriteAndFinish(&mReply, grpc::WriteOptions(), Status::OK);
    }

    void fail(Status status)
    {
        Finish(std::move(status));
    }

private:
    std::shared_ptr<State> mState;
    std::string const mMethod;
    ByteBuffer mRequest;
    ByteBuffer mReply;
    uint64_t mId = 0;
};

class UnimplementedReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit UnimplementedReactor(std::string const& method)
    {
        Finish(Status(StatusCode::UNIMPLEMENTED, "rank 0 does not serve " + method));
    }

    void OnDone() override
    {
        delete this;
    }
};

class Service final : public grpc::CallbackGenericService
{
public:
    explicit Service(std::shared_ptr<State> state)
        : mState(std::move(state))
    {
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* context) override
    {
        std::string_view method = context->method();
        if (method.substr(0, kServicePrefix.size()) != kServicePrefix)
        {
            return new UnimplementedReactor(std::string(method));
        }
        method.remove_prefix(kServicePrefix.size());
        if (method == "Submit")
        {
            return new IntakeReactor(mState, kSubmit);
        }
        if (method == "Cancel")
        {
            return new IntakeReactor(mState, kCancel);
        }
        if (method == "Steps")
        {
            return new StepsReactor(mState);
        }
        if (method == "Events")
        {
            return new EventsReactor(mState);
        }
        if (method == "Hello" || method == "Control")
        {
            return new CallReactor(mState, std::string(method));
        }
        return new UnimplementedReactor(std::string(method));
    }

private:
    std::shared_ptr<State> mState;
};

// The service and its gRPC server, as Python holds them.
class GrpcServer
{
public:
    GrpcServer(std::string const& address, int numLanes, bool postprocess)
        : mState(std::make_shared<State>(numLanes, postprocess))
        , mService(mState)
    {
        grpc::ServerBuilder builder;
        int port = 0;
        builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &port);
        builder.SetMaxReceiveMessageSize(-1);
        builder.SetMaxSendMessageSize(-1);
        builder.RegisterCallbackGenericService(&mService);
        mServer = builder.BuildAndStart();
        if (mServer == nullptr || port == 0)
        {
            throw std::runtime_error("the Engine service cannot listen on " + address);
        }
    }

    GrpcServer(GrpcServer const&) = delete;
    GrpcServer& operator=(GrpcServer const&) = delete;

    ~GrpcServer()
    {
        stop(0.0);
    }

    // The frames and cancellations queued since the last take, in order: (kind, data, objects,
    // handles). Waits up to ``timeout`` seconds (None: until there are some); None once stopped.
    nb::object take(std::optional<double> timeout)
    {
        std::deque<Intake> items;
        bool stopped = false;
        {
            nb::gil_scoped_release release;
            std::unique_lock lock(mState->mutex);
            auto ready = [this] { return !mState->intake.empty() || mState->stopped; };
            if (timeout)
            {
                mState->intakeReady.wait_for(lock, std::chrono::duration<double>(*timeout), ready);
            }
            else
            {
                mState->intakeReady.wait(lock, ready);
            }
            stopped = mState->stopped;
            items.swap(mState->intake);
        }
        if (stopped)
        {
            return nb::none();
        }
        nb::list out;
        for (auto const& item : items)
        {
            if (item.kind == kCancel)
            {
                out.append(nb::make_tuple(
                    static_cast<int>(kCancel), nb::bytes(item.data.data(), item.data.size()), nb::none(), nb::none()));
                continue;
            }
            nb::list objects;
            for (auto const& object : item.objects)
            {
                objects.append(nb::bytes(object.data(), object.size()));
            }
            nb::list handles;
            for (auto const handle : item.handles)
            {
                handles.append(nb::int_(handle));
            }
            out.append(nb::make_tuple(
                static_cast<int>(kSubmit), nb::bytes(item.data.data(), item.data.size()), objects, handles));
        }
        return out;
    }

    // How many frames and cancellation batches the service has queued for take.
    uint64_t received()
    {
        std::lock_guard lock(mState->mutex);
        return mState->received;
    }

    // The next Hello or Control call: (id, method, request); None once stopped.
    nb::object nextCall()
    {
        std::optional<PendingCall> call;
        {
            nb::gil_scoped_release release;
            std::unique_lock lock(mState->mutex);
            mState->callReady.wait(lock, [this] { return !mState->calls.empty() || mState->stopped; });
            if (!mState->stopped)
            {
                call = std::move(mState->calls.front());
                mState->calls.pop_front();
            }
        }
        if (!call)
        {
            return nb::none();
        }
        return nb::make_tuple(call->id, call->method, nb::bytes(call->request.data(), call->request.size()));
    }

    void reply(uint64_t id, nb::bytes const& data)
    {
        if (CallReactor* reactor = takeCall(id))
        {
            reactor->reply(std::string_view(data.c_str(), data.size()));
        }
    }

    void fail(uint64_t id, int code, std::string const& message)
    {
        if (CallReactor* reactor = takeCall(id))
        {
            reactor->fail(Status(static_cast<StatusCode>(code), message));
        }
    }

    // Queues a StepFrame (a StepOutput and its buffers) for the stream that reads ``lane``.
    void publish(int lane, nb::bytes const& output, nb::object const& buffers)
    {
        if (lane < 0 || static_cast<size_t>(lane) >= mState->lanes.size())
        {
            throw nb::index_error("no such lane");
        }
        std::vector<std::string_view> views;
        if (!buffers.is_none())
        {
            for (nb::handle buffer : buffers)
            {
                auto const bytes = nb::cast<nb::bytes>(buffer);
                views.emplace_back(bytes.c_str(), bytes.size());
            }
        }
        ByteBuffer frame = stepFrame(std::string_view(output.c_str(), output.size()), views);
        StepsReactor* reader = nullptr;
        StreamReactor::Action action = StreamReactor::Action::kNone;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped)
            {
                return;
            }
            Lane& l = mState->lanes[lane];
            l.frames.push_back(std::move(frame));
            reader = l.reader;
            if (reader != nullptr)
            {
                action = reader->nextLocked();
            }
        }
        if (reader != nullptr)
        {
            reader->act(action);
        }
    }

    // Sends an EngineEvent (the fatal error) on every Events stream, and on those that open later.
    void fatal(nb::bytes const& event)
    {
        std::vector<std::pair<EventsReactor*, StreamReactor::Action>> actions;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->fatal)
            {
                return;
            }
            mState->fatal = toBuffer(std::string_view(event.c_str(), event.size()));
            // nextLocked can take a stream off the list
            for (EventsReactor* events : std::vector<EventsReactor*>(mState->eventStreams))
            {
                actions.emplace_back(events, events->nextLocked());
            }
        }
        for (auto& [events, action] : actions)
        {
            events->act(action);
        }
    }

    // Ends every Steps stream after the frames already published (waiting up to ``grace``
    // seconds), then stops the server; Python's waits return None.
    void stop(double grace)
    {
        if (mServer == nullptr)
        {
            return;
        }
        auto const deadline = std::chrono::system_clock::now()
            + std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(grace));
        std::vector<std::pair<StreamReactor*, StreamReactor::Action>> actions;
        std::vector<CallReactor*> unanswered;
        {
            std::lock_guard lock(mState->mutex);
            mState->closing = true;
            for (auto& lane : mState->lanes)
            {
                if (StepsReactor* reader = lane.reader)
                {
                    actions.emplace_back(reader, reader->nextLocked());
                }
            }
            // nextLocked can take a stream off the list
            for (EventsReactor* events : std::vector<EventsReactor*>(mState->eventStreams))
            {
                actions.emplace_back(events, events->nextLocked());
            }
        }
        for (auto& [reactor, action] : actions)
        {
            reactor->act(action);
        }
        {
            std::unique_lock lock(mState->mutex);
            mState->readerGone.wait_until(lock, deadline,
                [this]
                {
                    for (auto const& lane : mState->lanes)
                    {
                        if (lane.reader != nullptr)
                        {
                            return false;
                        }
                    }
                    return true;
                });
            mState->stopped = true;
            mState->intakeReady.notify_all();
            mState->callReady.notify_all();
            for (auto& [id, reactor] : mState->unanswered)
            {
                unanswered.push_back(reactor);
            }
            mState->unanswered.clear();
            mState->calls.clear();
        }
        for (CallReactor* reactor : unanswered)
        {
            reactor->fail(Status(StatusCode::UNAVAILABLE, "the engine stopped"));
        }
        // calls still open past the deadline are cancelled, and each reactor finishes on that
        mServer->Shutdown(deadline);
        mServer.reset();
    }

private:
    CallReactor* takeCall(uint64_t id)
    {
        std::lock_guard lock(mState->mutex);
        auto it = mState->unanswered.find(id);
        if (it == mState->unanswered.end())
        {
            return nullptr;
        }
        CallReactor* reactor = it->second;
        mState->unanswered.erase(it);
        return reactor;
    }

    std::shared_ptr<State> mState;
    Service mService;
    std::unique_ptr<grpc::Server> mServer;
};

} // namespace

void initBindings(nb::module_& m)
{
    m.attr("SUBMIT") = static_cast<int>(kSubmit);
    m.attr("CANCEL") = static_cast<int>(kCancel);
    nb::class_<GrpcServer>(m, "GrpcServer",
        "Rank 0's Engine service over gRPC, served on gRPC's threads without the GIL. Python takes the "
        "submitted frames and the Hello and Control calls, and publishes each step's frames into the lanes.")
        .def(
            nb::init<std::string const&, int, bool>(), nb::arg("address"), nb::arg("num_lanes"), nb::arg("postprocess"))
        .def("take", &GrpcServer::take, nb::arg("timeout") = nb::none(),
            "The (kind, data, objects, handles) of the frames and cancellations queued since the last take; "
            "None once stopped.")
        .def("received", &GrpcServer::received, "How many frames and cancellation batches were queued.")
        .def("next_call", &GrpcServer::nextCall,
            "The next Hello or Control call: (id, method, request); None once "
            "stopped.")
        .def("reply", &GrpcServer::reply, nb::arg("id"), nb::arg("data"))
        .def("fail", &GrpcServer::fail, nb::arg("id"), nb::arg("code"), nb::arg("message"))
        .def("publish", &GrpcServer::publish, nb::arg("lane"), nb::arg("output"), nb::arg("buffers") = nb::none())
        .def("fatal", &GrpcServer::fatal, nb::arg("event"))
        .def("stop", &GrpcServer::stop, nb::arg("grace"), nb::call_guard<nb::gil_scoped_release>());
}

} // namespace tensorrt_llm::nanobind::engine_service

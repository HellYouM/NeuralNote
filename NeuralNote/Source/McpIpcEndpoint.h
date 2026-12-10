#pragma once

//
// McpIpcEndpoint – Unix-domain socket endpoint for the MCP bridge.
//
// A single instance lives in the standalone NeuralNoteAudioProcessor.  It opens
// a listening socket in a per-user private directory, accepts one client at a
// time, reads length-prefixed JSON requests on its own IO thread and dispatches
// them to the message thread.  Responses are *enqueued* from the message thread
// and written back by the IO thread, so the message thread never blocks on a
// slow or stalled client.
//
// Thread model
// ────────────
//   IO thread:   owns mListenFd and mClientFd.  Uses poll() to multiplex an
//                incoming-request read with an outbound-response write, both
//                with bounded timeouts.  Dequeues responses from mOutbox.
//
//   Message thread (JUCE):  the dispatched request handler runs here via
//                MessageManager::callAsync.  sendResponse() only pushes bytes
//                onto mOutbox and wakes the IO thread through a self-pipe; it
//                performs no socket I/O and never blocks.
//
// Framing
// ───────
//   4-byte big-endian uint32 payload length  +  UTF-8 JSON bytes.
//   Maximum payload: kMaxFrameBytes (1 MiB).
//
// Lifecycle
// ─────────
//   Disabled by default.  enable() opens the socket and starts the IO thread.
//   shutdown() stops the thread, closes the sockets, drains the outbox and
//   removes the socket file this launch owns.

#ifndef JUCE_STANDALONE_APPLICATION
// Only compiled into the Standalone target; the plugin formats have no IPC.
#else

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <JuceHeader.h>

class NeuralNoteAudioProcessor;

class McpIpcEndpoint
{
public:
    // Maximum JSON payload accepted in either direction.
    static constexpr std::uint32_t kMaxFrameBytes = 1u << 20u; // 1 MiB
    // Per-poll wait for the IO thread, in milliseconds.  Bounds every wait so a
    // stalled peer cannot park the thread indefinitely and shutdown stays prompt.
    static constexpr int kPollTimeoutMs = 500;
    // Cap on buffered outbound bytes.  A client that never reads is dropped
    // rather than letting the queue grow without bound.
    static constexpr std::size_t kMaxOutboxBytes = 8u << 20u; // 8 MiB
    // Overall deadline for reading one complete request frame, in milliseconds.
    // Bounds the whole header+payload read so repeated poll() ticks cannot let a
    // trickling peer hold the connection open forever.
    static constexpr int kReadFrameDeadlineMs = 60'000;  // 60 s
    // Overall deadline for flushing the current outbox to a client, in ms.  A
    // client that stops reading is dropped once this elapses.
    static constexpr int kWriteFlushDeadlineMs = 60'000; // 60 s

    /**
     * Called on the message thread with the JSON text of one request and the
     * connection generation it arrived on.  The handler should call
     * endpoint.sendResponse(responseJson, generation) with the same generation
     * so a late reply from a now-closed connection is dropped rather than
     * delivered to a new client.
     */
    using RequestHandler =
        std::function<void(const std::string& requestJson, std::uint64_t generation)>;

    explicit McpIpcEndpoint(NeuralNoteAudioProcessor& inProcessor, std::string socketPath = {});
    ~McpIpcEndpoint();

    /**
     * Install the message-thread request handler before calling enable().
     */
    void setRequestHandler(RequestHandler inHandler);

    /**
     * Open the listening socket and start the IO thread.  Must be called on
     * the message thread.  Returns false (with a log message) if the socket
     * path is already occupied by another live instance.
     */
    bool enable();

    /**
     * Enqueue inResponseJson for the client on connection generation
     * inGeneration.  Thread-safe and non-blocking: it copies the framed bytes
     * into the outbox and wakes the IO thread.  No-op if no client is connected
     * or if inGeneration is stale (the connection it belongs to has since been
     * replaced), so a late reply can never reach a newer client.  Safe to call
     * from the message thread.
     */
    void sendResponse(const std::string& inResponseJson, std::uint64_t inGeneration);

    /** @return The current connection generation (changes on accept/disconnect). */
    std::uint64_t currentGeneration() const noexcept { return mGeneration.load(); }

    /** @return The socket file path this instance owns, or empty before enable(). */
    const std::string& socketPath() const noexcept { return mSocketPath; }

    /** @return True after enable() succeeds and before shutdown(). */
    bool isEnabled() const noexcept { return mEnabled.load(); }

    /**
     * Close the client connection (if any), stop the IO thread and remove the
     * socket file.  Safe to call more than once.
     */
    void shutdown();

private:
    friend struct McpEndpointTestAccess;
    using Clock = std::chrono::steady_clock;
    int mReadDeadlineMs = kReadFrameDeadlineMs;
    int mWriteDeadlineMs = kWriteFlushDeadlineMs;
    Clock::time_point mWriteDeadline {}; // guarded by mOutboxMutex
    bool _writeExpired();
    void _removeOwnedSocket();
    std::uint64_t mSocketDevice = 0, mSocketInode = 0;
    // IO thread entry point: accept a client, then poll() read+write until the
    // client disconnects or shutdown fires.
    void _ioLoop();

    // Service one connected client fd until disconnect / shutdown.
    void _serviceClient(int inClientFd);
    void _dispatchRequest(std::string payload);

    // Read exactly inBytes from inFd into outBuf, honouring shutdown and the
    // poll timeout.  Returns false on EOF, error or shutdown.
    bool _readExact(int inFd, void* outBuf, std::size_t inBytes, Clock::time_point deadline);

    // Drain as much of the outbox as the socket will currently take, without
    // blocking.  Returns false on a write error (client gone).
    bool _flushOutbox(int inFd);

    // Clear any queued outbound bytes (on disconnect / shutdown).
    void _clearOutbox();

    NeuralNoteAudioProcessor& mProcessor;

    RequestHandler mHandler;

    std::string mSocketPath;

    // POSIX file descriptors.  -1 = closed.  Owned by the IO thread after enable().
    int mListenFd = -1;
    std::atomic<int> mClientFd {-1};

    // Self-pipe: writing a byte to mWakePipe[1] wakes the IO thread's poll().
    int mWakePipe[2] = {-1, -1};

    std::atomic<bool> mEnabled  {false};
    std::atomic<bool> mShutdown {false};

    // Incremented by the IO thread on accept and disconnect. A request
    // dispatched to the message thread carries the generation it arrived on, and
    // sendResponse() drops it if the generation has since advanced.
    std::atomic<std::uint64_t> mGeneration {0};

    // Shared alive-flag. callAsync lambdas capture a copy and check it before
    // touching the endpoint, so a queued callback that runs after the endpoint
    // is destroyed is a safe no-op rather than a use-after-free.
    std::shared_ptr<std::atomic<bool>> mAlive {std::make_shared<std::atomic<bool>>(true)};

    std::thread mIoThread;

    // Outbound queue, written by the message thread, drained by the IO thread.
    std::mutex              mOutboxMutex;
    std::deque<std::string> mOutbox;      // each entry is one fully framed message
    std::size_t             mOutboxBytes = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(McpIpcEndpoint)
};

#endif // JUCE_STANDALONE_APPLICATION

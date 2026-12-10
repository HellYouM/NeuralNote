//
// McpIpcEndpoint.cpp
//

#include "McpIpcEndpoint.h"

#ifndef JUCE_STANDALONE_APPLICATION
// Nothing to compile in plugin formats.
#else

#include <cerrno>
#include <cstring>

// POSIX socket headers (macOS / Linux).
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>

#include "NnLogger.h"
#include "PluginProcessor.h"

// ─── Helpers ──────────────────────────────────────────────────────────────────

static std::string _socketDirectory()
{
    // JUCE userApplicationDataDirectory is ~/Library on macOS and ~/.config on
    // Linux, so the directory is ~/Library/NeuralNote or ~/.config/NeuralNote.
    // The Python companion mirrors this exact resolution.
    auto dir = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                   .getChildFile("NeuralNote");
    dir.createDirectory();
    return dir.getFullPathName().toStdString();
}

static std::string _buildSocketPath()
{
    return _socketDirectory() + "/mcp_bridge.sock";
}

// Swap a 32-bit value to/from big-endian (network byte order).
static std::uint32_t _hostToBE32(std::uint32_t v)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap32(v);
#else
    return v;
#endif
}

static std::uint32_t _be32ToHost(std::uint32_t v)
{
    return _hostToBE32(v); // same operation
}

static void _setNonBlocking(int fd)
{
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0)
        ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

// ─── McpIpcEndpoint ───────────────────────────────────────────────────────────

McpIpcEndpoint::McpIpcEndpoint(NeuralNoteAudioProcessor& inProcessor, std::string socketPath)
    : mProcessor(inProcessor), mSocketPath(std::move(socketPath))
{
    (void)mProcessor; // Reserved for future context; suppresses unused-private-field warning.
}

McpIpcEndpoint::~McpIpcEndpoint()
{
    // Mark the endpoint dead first, so any already-queued callAsync lambda that
    // runs during/after teardown becomes a safe no-op.
    mAlive->store(false);
    shutdown();
}

void McpIpcEndpoint::setRequestHandler(RequestHandler inHandler)
{
    mHandler = std::move(inHandler);
}

bool McpIpcEndpoint::enable()
{
    jassert(juce::MessageManager::getInstance()->isThisTheMessageThread());

    if (mEnabled.load())
        return true;

    if (mSocketPath.empty())
        mSocketPath = _buildSocketPath();

    // Only remove a confirmed stale socket, and only if its identity did not
    // change during the probe. Permission/probe errors are not proof of staleness.
    struct stat existing {};
    if (::lstat(mSocketPath.c_str(), &existing) == 0)
    {
        if (!S_ISSOCK(existing.st_mode))
            return false;
        int probe = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (probe < 0)
            return false;
        _setNonBlocking(probe);
        struct sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        ::strncpy(addr.sun_path, mSocketPath.c_str(), sizeof(addr.sun_path) - 1);
        const int result = ::connect(probe, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
        const int error = errno;
        ::close(probe);
        if (result == 0 || (error != ECONNREFUSED && error != ENOENT))
            return false;
        struct stat current {};
        if (::lstat(mSocketPath.c_str(), &current) == 0)
        {
            if (current.st_dev != existing.st_dev || current.st_ino != existing.st_ino)
                return false;
            if (::unlink(mSocketPath.c_str()) != 0)
                return false;
        }
    }

    mListenFd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (mListenFd < 0)
    {
        NnLogger::write(NnLogger::Level::Error,
                        juce::String("McpIpcEndpoint: socket() failed: ") + juce::String(::strerror(errno)));
        return false;
    }

    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    ::strncpy(addr.sun_path, mSocketPath.c_str(), sizeof(addr.sun_path) - 1);

    if (::bind(mListenFd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0)
    {
        NnLogger::write(NnLogger::Level::Error,
                        juce::String("McpIpcEndpoint: bind() failed: ") + juce::String(::strerror(errno)));
        ::close(mListenFd);
        mListenFd = -1;
        return false;
    }

    struct stat owned {};
    if (::lstat(mSocketPath.c_str(), &owned) != 0)
    {
        ::close(mListenFd);
        mListenFd = -1;
        return false;
    }
    mSocketDevice = static_cast<std::uint64_t>(owned.st_dev);
    mSocketInode = static_cast<std::uint64_t>(owned.st_ino);
    ::chmod(mSocketPath.c_str(), 0600);

    if (::listen(mListenFd, /*backlog=*/1) < 0)
    {
        NnLogger::write(NnLogger::Level::Error,
                        juce::String("McpIpcEndpoint: listen() failed: ") + juce::String(::strerror(errno)));
        _removeOwnedSocket();
        ::close(mListenFd);
        mListenFd = -1;
        return false;
    }

    // Self-pipe used to wake the IO thread's poll() when a response is enqueued
    // or shutdown is requested.
    if (::pipe(mWakePipe) != 0)
    {
        NnLogger::write(NnLogger::Level::Error,
                        juce::String("McpIpcEndpoint: pipe() failed: ") + juce::String(::strerror(errno)));
        _removeOwnedSocket();
        ::close(mListenFd);
        mListenFd = -1;
        return false;
    }
    _setNonBlocking(mWakePipe[0]);
    _setNonBlocking(mWakePipe[1]);

    mAlive = std::make_shared<std::atomic<bool>>(true);
    mShutdown.store(false);
    mEnabled.store(true);
    mIoThread = std::thread([this] { _ioLoop(); });

    NnLogger::write(NnLogger::Level::Info, juce::String("McpIpcEndpoint: listening on ") + mSocketPath);
    return true;
}

void McpIpcEndpoint::sendResponse(const std::string& inResponseJson, std::uint64_t inGeneration)
{
    // Non-blocking: frame the message, append it to the outbox, and wake the IO
    // thread. Performs no socket I/O, so it is safe on the message thread.
    if (!mEnabled.load() || mClientFd.load() < 0)
        return;

    // Drop a reply whose connection has already been replaced: the request it
    // answers arrived on an older generation, so a newer client must not see it.
    if (inGeneration != mGeneration.load())
    {
        NnLogger::write(NnLogger::Level::Info,
                        "McpIpcEndpoint: dropping response from a stale connection generation");
        return;
    }

    const auto len = static_cast<std::uint32_t>(inResponseJson.size());
    if (len > kMaxFrameBytes)
    {
        NnLogger::write(NnLogger::Level::Warning, "McpIpcEndpoint: response too large, dropping");
        return;
    }

    std::string framed;
    framed.reserve(4 + inResponseJson.size());
    const std::uint32_t lenBE = _hostToBE32(len);
    framed.append(reinterpret_cast<const char*>(&lenBE), 4);
    framed.append(inResponseJson);

    {
        std::lock_guard<std::mutex> lock(mOutboxMutex);
        // Recheck under the same lock used when closing/changing sessions.
        if (inGeneration != mGeneration.load() || mClientFd.load() < 0 || !mEnabled.load())
            return;
        if (mOutboxBytes + framed.size() > kMaxOutboxBytes)
        {
            // The client is not draining; dropping avoids unbounded growth.
            NnLogger::write(NnLogger::Level::Warning, "McpIpcEndpoint: outbox full, dropping response");
            return;
        }
        if (mOutbox.empty())
            mWriteDeadline = Clock::now() + std::chrono::milliseconds(mWriteDeadlineMs);
        mOutboxBytes += framed.size();
        mOutbox.push_back(std::move(framed));
    }

    // Wake poll(). Best-effort; a full pipe already means a wake is pending.
    const char byte = 1;
    ::write(mWakePipe[1], &byte, 1);
}

void McpIpcEndpoint::shutdown()
{
    if (!mEnabled.load())
        return;

    mAlive->store(false); // Never reactivate callbacks from this enable cycle.
    mShutdown.store(true);
    mEnabled.store(false);

    // Wake the IO thread's poll() so it observes mShutdown promptly.
    if (mWakePipe[1] >= 0)
    {
        const char byte = 1;
        ::write(mWakePipe[1], &byte, 1);
    }

    // Also break any blocking accept() on the listen fd.
    if (mListenFd >= 0)
        ::shutdown(mListenFd, SHUT_RDWR);

    if (mIoThread.joinable())
        mIoThread.join();

    // The IO thread has exited; close everything it owned.
    if (mListenFd >= 0)
    {
        ::close(mListenFd);
        mListenFd = -1;
    }
    const int client = mClientFd.exchange(-1);
    if (client >= 0)
        ::close(client);

    if (mWakePipe[0] >= 0) { ::close(mWakePipe[0]); mWakePipe[0] = -1; }
    if (mWakePipe[1] >= 0) { ::close(mWakePipe[1]); mWakePipe[1] = -1; }

    _clearOutbox();

    // Remove our socket file. Use ::unlink directly: JUCE's File::deleteFile
    // refuses a socket node (it is not a regular file), which would leave a
    // stale socket behind and make the next enable() report "occupied".
    _removeOwnedSocket();

    NnLogger::write(NnLogger::Level::Info, "McpIpcEndpoint: shut down");
}

// ─── Private ──────────────────────────────────────────────────────────────────

void McpIpcEndpoint::_ioLoop()
{
    while (!mShutdown.load())
    {
        // ── Accept one client (poll the listen fd so shutdown is prompt) ────
        struct pollfd pfds[2];
        pfds[0].fd = mListenFd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = mWakePipe[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;

        const int pr = ::poll(pfds, 2, kPollTimeoutMs);
        if (mShutdown.load())
            break;
        if (pr < 0)
        {
            if (errno == EINTR)
                continue;
            NnLogger::write(NnLogger::Level::Error,
                            juce::String("McpIpcEndpoint: poll(accept) failed: ") + juce::String(::strerror(errno)));
            break;
        }

        // Drain any wake bytes.
        if (pfds[1].revents & POLLIN)
        {
            char buf[64];
            while (::read(mWakePipe[0], buf, sizeof(buf)) > 0) { }
        }

        if (!(pfds[0].revents & POLLIN))
            continue; // timeout or wake only

        int clientFd = ::accept(mListenFd, nullptr, nullptr);
        if (clientFd < 0)
        {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            if (!mShutdown.load())
                NnLogger::write(NnLogger::Level::Error,
                                juce::String("McpIpcEndpoint: accept() failed: ") + juce::String(::strerror(errno)));
            break;
        }

        _setNonBlocking(clientFd);
        // New connection: advance the generation so any in-flight response from
        // a previous connection is dropped by sendResponse(), and the outbox
        // starts clean for this client.
        _clearOutbox();
        mGeneration.fetch_add(1);
        mClientFd.store(clientFd);
        NnLogger::write(NnLogger::Level::Info, "McpIpcEndpoint: client connected");

        _serviceClient(clientFd);

        // Client gone. Drop any undelivered responses so a new client starts clean.
        {
            std::lock_guard<std::mutex> lock(mOutboxMutex);
            mClientFd.store(-1);
            mGeneration.fetch_add(1); // Invalidate queued calls immediately on disconnect.
        }
        ::close(clientFd);
        _clearOutbox();
        NnLogger::write(NnLogger::Level::Info, "McpIpcEndpoint: client disconnected");
    }
}

void McpIpcEndpoint::_serviceClient(int inClientFd)
{
    while (!mShutdown.load())
    {
        if (_writeExpired())
            return;
        // Decide whether we have anything to write.
        bool wantWrite;
        {
            std::lock_guard<std::mutex> lock(mOutboxMutex);
            wantWrite = !mOutbox.empty();
        }

        struct pollfd pfds[2];
        pfds[0].fd = inClientFd;
        pfds[0].events = POLLIN | (wantWrite ? POLLOUT : 0);
        pfds[0].revents = 0;
        pfds[1].fd = mWakePipe[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;

        const int pr = ::poll(pfds, 2, kPollTimeoutMs);
        if (mShutdown.load())
            return;
        if (pr < 0)
        {
            if (errno == EINTR)
                continue;
            return; // error – treat as disconnect
        }

        // Drain wake bytes (new response enqueued or shutdown).
        if (pfds[1].revents & POLLIN)
        {
            char buf[64];
            while (::read(mWakePipe[0], buf, sizeof(buf)) > 0) { }
        }

        // Peer closed or error.
        if (pfds[0].revents & (POLLHUP | POLLERR | POLLNVAL))
            return;

        // ── Writable: flush as much of the outbox as the socket will take ──
        if (pfds[0].revents & POLLOUT)
        {
            if (!_flushOutbox(inClientFd))
                return; // write error
        }

        // ── Readable: read exactly one framed request ──────────────────────
        if (pfds[0].revents & POLLIN)
        {
            const auto deadline = Clock::now() + std::chrono::milliseconds(mReadDeadlineMs);
            std::uint32_t lenBE = 0;
            if (!_readExact(inClientFd, &lenBE, 4, deadline))
                return; // EOF / error / shutdown

            const std::uint32_t len = _be32ToHost(lenBE);
            if (len == 0 || len > kMaxFrameBytes)
            {
                NnLogger::write(NnLogger::Level::Warning,
                                juce::String("McpIpcEndpoint: bad frame length ") + juce::String((int) len));
                return;
            }

            std::string payload(len, '\0');
            if (!_readExact(inClientFd, payload.data(), len, deadline))
                return;

            _dispatchRequest(std::move(payload));
        }
    }
}

void McpIpcEndpoint::_dispatchRequest(std::string payload)
{
    if (!mHandler)
        return;
    const std::uint64_t gen = mGeneration.load();
    auto alive = mAlive;
    juce::MessageManager::callAsync(
        [this, alive, gen, framePayload = std::move(payload)]() mutable {
            // shutdown and destruction run on the message thread, as does this
            // callback. Check the per-enable token before dereferencing this.
            if (!alive->load())
                return;
            if (mEnabled.load() && mClientFd.load() >= 0
                && gen == mGeneration.load() && mHandler)
                mHandler(framePayload, gen);
        });
}

bool McpIpcEndpoint::_readExact(int inFd, void* outBuf, std::size_t inBytes, Clock::time_point deadline)
{
    auto* ptr = static_cast<char*>(outBuf);
    std::size_t remaining = inBytes;

    while (remaining > 0)
    {
        if (mShutdown.load())
            return false;

        if (Clock::now() >= deadline || _writeExpired())
        {
            NnLogger::write(NnLogger::Level::Warning,
                            "McpIpcEndpoint: read frame deadline exceeded; dropping connection");
            return false;
        }

        const ssize_t n = ::recv(inFd, ptr, remaining, 0);
        if (n > 0)
        {
            ptr       += n;
            remaining -= static_cast<std::size_t>(n);
            continue;
        }
        if (n == 0)
            return false; // peer closed

        if (errno == EAGAIN || errno == EWOULDBLOCK)
        {
            // Bounded wait for more data; keeps shutdown responsive. The per-poll
            // wait is also clamped to whatever remains of the overall deadline.
            const int waitMs = static_cast<int>(std::min<std::int64_t>(
                kPollTimeoutMs, std::max<std::int64_t>(0,
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count())));
            struct pollfd pfds[2];
            pfds[0].fd = inFd;
            pfds[0].events = POLLIN;
            pfds[0].revents = 0;
            pfds[1].fd = mWakePipe[0];
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;
            const int pr = ::poll(pfds, 2, waitMs);
            if (pr < 0 && errno != EINTR)
                return false;
            if (pfds[1].revents & POLLIN)
            {
                char buf[64];
                while (::read(mWakePipe[0], buf, sizeof(buf)) > 0) { }
            }
            if (pfds[0].revents & (POLLHUP | POLLERR | POLLNVAL))
                return false;
            continue;
        }
        if (errno == EINTR)
            continue;
        return false; // real error
    }
    return true;
}

bool McpIpcEndpoint::_flushOutbox(int inFd)
{
    for (;;)
    {
        std::string front;
        {
            std::lock_guard<std::mutex> lock(mOutboxMutex);
            if (mOutbox.empty())
                return true;
            front = mOutbox.front();
        }

        std::size_t offset = 0;
        while (offset < front.size())
        {
            if (mShutdown.load() || _writeExpired())
            {
                NnLogger::write(NnLogger::Level::Warning,
                                "McpIpcEndpoint: write flush deadline exceeded; dropping connection");
                return false;
            }
            const ssize_t n = ::send(inFd, front.data() + offset, front.size() - offset, MSG_NOSIGNAL);
            if (n > 0)
            {
                offset += static_cast<std::size_t>(n);
                continue;
            }
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            {
                // Socket buffer full. Keep the unsent remainder at the front and
                // return to poll(); the next POLLOUT resumes the flush. The
                // persistent mWriteDeadline bounds all subsequent resumes.
                if (offset > 0)
                {
                    std::lock_guard<std::mutex> lock(mOutboxMutex);
                    mOutboxBytes -= offset;
                    mOutbox.front().erase(0, offset);
                }
                return true;
            }
            if (n < 0 && errno == EINTR)
                continue;
            return false; // write error – client gone
        }

        // Whole message sent; pop it.
        {
            std::lock_guard<std::mutex> lock(mOutboxMutex);
            mOutboxBytes -= mOutbox.front().size();
            mOutbox.pop_front();
            if (mOutbox.empty())
                mWriteDeadline = {};
        }
    }
}

void McpIpcEndpoint::_clearOutbox()
{
    std::lock_guard<std::mutex> lock(mOutboxMutex);
    mOutbox.clear();
    mOutboxBytes = 0;
    mWriteDeadline = {};
}

bool McpIpcEndpoint::_writeExpired()
{
    std::lock_guard<std::mutex> lock(mOutboxMutex);
    return !mOutbox.empty() && Clock::now() >= mWriteDeadline;
}

void McpIpcEndpoint::_removeOwnedSocket()
{
    struct stat current {};
    if (mSocketInode != 0 && ::lstat(mSocketPath.c_str(), &current) == 0
        && static_cast<std::uint64_t>(current.st_dev) == mSocketDevice
        && static_cast<std::uint64_t>(current.st_ino) == mSocketInode)
        ::unlink(mSocketPath.c_str());
    mSocketInode = 0;
}

#endif // JUCE_STANDALONE_APPLICATION

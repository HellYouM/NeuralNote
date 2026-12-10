//
// Created by Damien Ronssin on 17.10.26.
//

#include "InterprocessFileLock.h"

#if JUCE_WINDOWS
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace InterprocessFileLock
{
namespace
{
constexpr int POLL_INTERVAL_MS = 10;

/** True once the deadline has passed, or immediately when no waiting was requested. */
bool reachedDeadline(int inTimeoutMs, int64_t inDeadlineMillis)
{
    return inTimeoutMs <= 0 || juce::Time::currentTimeMillis() >= inDeadlineMillis;
}
} // namespace

Lock::Lock(juce::File inLockFile)
    : mLockFile(std::move(inLockFile))
{
}

Lock::~Lock()
{
    release();
}

#if JUCE_WINDOWS

bool Lock::tryAcquire(int inTimeoutMs)
{
    if (mHeld) {
        return true;
    }

    // A filesystem error creating the lock file's folder is a failed acquisition, not something to
    // work around: without a lock file there is no mutual exclusion.
    if (!mLockFile.getParentDirectory().createDirectory()) {
        return false;
    }

    const HANDLE handle = CreateFileW(mLockFile.getFullPathName().toWideCharPointer(),
                                      GENERIC_READ | GENERIC_WRITE,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE,
                                      nullptr,
                                      OPEN_ALWAYS,
                                      FILE_ATTRIBUTE_NORMAL,
                                      nullptr);

    if (handle == INVALID_HANDLE_VALUE) {
        return false;
    }

    const int64_t deadline = juce::Time::currentTimeMillis() + inTimeoutMs;

    for (;;) {
        OVERLAPPED overlapped {};
        overlapped.Offset = 0;
        overlapped.OffsetHigh = 0;

        if (LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &overlapped)) {
            mHandle = handle;
            mHeld = true;
            return true;
        }

        const DWORD error = GetLastError();

        // Anything other than "held by someone else" is a real failure, not contention.
        if (error != ERROR_LOCK_VIOLATION && error != ERROR_IO_PENDING) {
            CloseHandle(handle);
            return false;
        }

        if (reachedDeadline(inTimeoutMs, deadline)) {
            CloseHandle(handle);
            return false;
        }

        juce::Thread::sleep(POLL_INTERVAL_MS);
    }
}

void Lock::release()
{
    if (!mHeld) {
        return;
    }

    const HANDLE handle = static_cast<HANDLE>(mHandle);

    OVERLAPPED overlapped {};
    UnlockFileEx(handle, 0, 1, 0, &overlapped);
    CloseHandle(handle);

    mHandle = nullptr;
    mHeld = false;
}

#else

bool Lock::tryAcquire(int inTimeoutMs)
{
    if (mHeld) {
        return true;
    }

    if (!mLockFile.getParentDirectory().createDirectory()) {
        return false;
    }

    // O_CREAT so the first holder creates the file; 0600 since it is only a lock, never read.
    const int descriptor = ::open(mLockFile.getFullPathName().toRawUTF8(), O_RDWR | O_CREAT, 0600);

    // A negative descriptor is a genuine failure. Unlike JUCE, descriptor 0 is a valid result and is
    // not treated as an error here.
    if (descriptor < 0) {
        return false;
    }

    struct flock lockInfo;
    zerostruct(lockInfo);
    lockInfo.l_type = F_WRLCK;
    lockInfo.l_whence = SEEK_SET;
    lockInfo.l_start = 0;
    lockInfo.l_len = 0;

    const int64_t deadline = juce::Time::currentTimeMillis() + inTimeoutMs;

    for (;;) {
        if (::fcntl(descriptor, F_SETLK, &lockInfo) == 0) {
            mFileDescriptor = descriptor;
            mHeld = true;
            return true;
        }

        const int error = errno;

        if (error == EINTR) {
            continue;
        }

        // EACCES/EAGAIN mean "someone else holds it"; anything else is a real failure.
        if (error != EACCES && error != EAGAIN) {
            ::close(descriptor);
            return false;
        }

        if (reachedDeadline(inTimeoutMs, deadline)) {
            ::close(descriptor);
            return false;
        }

        juce::Thread::sleep(POLL_INTERVAL_MS);
    }
}

void Lock::release()
{
    if (!mHeld) {
        return;
    }

    struct flock lockInfo;
    zerostruct(lockInfo);
    lockInfo.l_type = F_UNLCK;
    lockInfo.l_whence = SEEK_SET;
    lockInfo.l_start = 0;
    lockInfo.l_len = 0;

    ::fcntl(mFileDescriptor, F_SETLK, &lockInfo);
    ::close(mFileDescriptor);

    mFileDescriptor = -1;
    mHeld = false;
}

#endif
} // namespace InterprocessFileLock

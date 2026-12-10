//
// Created by Damien Ronssin on 17.10.26.
//

#ifndef NN_INTERPROCESSFILELOCK_H
#define NN_INTERPROCESSFILELOCK_H

#include <JuceHeader.h>

namespace InterprocessFileLock
{
/**
 * A bounded, application-owned advisory file lock.
 *
 * Why not juce::InterProcessLock directly: its POSIX implementation
 * (ThirdParty/JUCE/modules/juce_core/native/juce_SharedCode_posix.h, createLockFile/enter) decides
 * success from whether its internal handle pointer is non-null, and it deliberately returns true
 * when locking fails for reasons other than a filesystem error ("Failure to lock still returns
 * true"). Some filesystem-error paths also leave the handle open but unlocked. So enter() returning
 * true does not by itself prove the lock is held.
 *
 * This wrapper makes the guarantee explicit and owns the whole decision:
 *   - the lock file is opened/created here and any failure to do so is a failed acquisition;
 *   - acquisition is a non-blocking fcntl(LockFileEx) retried until the timeout;
 *   - any error other than "already locked by someone else" (or a retried EINTR) is a failure;
 *   - a timeout is a failure after the partial state has been released.
 * tryAcquire() therefore returns true only when this object actually holds the lock, and it can be
 * relied on to report a filesystem error as a failure rather than as success.
 *
 * The lock file is a caller-chosen path, normally a sibling of the file it protects, so it lives in
 * the application's own directory rather than JUCE's shared cache directory.
 */
class Lock
{
public:
    explicit Lock(juce::File inLockFile);
    ~Lock();

    Lock(const Lock&) = delete;
    Lock& operator=(const Lock&) = delete;

    /**
     * Tries to take the lock, waiting up to `inTimeoutMs` while another process holds it.
     * `inTimeoutMs <= 0` makes a single non-blocking attempt. Returns true only when the lock is
     * held on return; never throws.
     */
    bool tryAcquire(int inTimeoutMs);

    /** Releases the lock if held. Safe to call more than once. */
    void release();

    bool isHeld() const noexcept { return mHeld; }

private:
    juce::File mLockFile;
    bool mHeld = false;

#if JUCE_WINDOWS
    void* mHandle = nullptr;
#else
    int mFileDescriptor = -1;
#endif
};
} // namespace InterprocessFileLock

#endif // NN_INTERPROCESSFILELOCK_H

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace accel {

// Hand-rolled Type Erasure with Small Buffer Optimization (SBO).
// Demonstrates how std::function works internally and avoids heap allocation for small closures.
template <typename Signature, std::size_t BufferSize = 48> class SmallCallable;

template <typename R, typename... Args, std::size_t BufferSize>
class SmallCallable<R(Args...), BufferSize> {
    struct VTable {
        R (*invoke)(void *, Args &&...);
        void (*move_construct)(void *dst, void *src) noexcept;
        void (*destroy)(void *) noexcept;
        bool is_heap;
    };

    template <typename Fn> static constexpr bool fits_inline() noexcept {
        return sizeof(Fn) <= BufferSize && alignof(Fn) <= alignof(std::max_align_t) &&
               std::is_nothrow_move_constructible_v<Fn>;
    }

    template <typename Fn> static const VTable *vtable_for() noexcept {
        if constexpr (fits_inline<Fn>()) {
            static const VTable tbl{
                [](void *storage, Args &&...args) -> R {
                    return (*static_cast<Fn *>(storage))(std::forward<Args>(args)...);
                },
                [](void *dst, void *src) noexcept {
                    ::new (dst) Fn(std::move(*static_cast<Fn *>(src)));
                },
                [](void *storage) noexcept { static_cast<Fn *>(storage)->~Fn(); },
                false,
            };
            return &tbl;
        } else {
            static const VTable tbl{
                [](void *storage, Args &&...args) -> R {
                    auto *ptr = *static_cast<Fn **>(storage);
                    return (*ptr)(std::forward<Args>(args)...);
                },
                [](void *dst, void *src) noexcept {
                    auto **src_ptr = static_cast<Fn **>(src);
                    ::new (dst) Fn *(*src_ptr);
                    *src_ptr = nullptr;
                },
                [](void *storage) noexcept {
                    auto *ptr = *static_cast<Fn **>(storage);
                    delete ptr;
                },
                true,
            };
            return &tbl;
        }
    }

  public:
    SmallCallable() noexcept = default;
    SmallCallable(std::nullptr_t) noexcept {}

    template <typename Fn,
              typename Decayed = std::decay_t<Fn>,
              typename = std::enable_if_t<!std::is_same_v<Decayed, SmallCallable> &&
                                          std::is_invocable_r_v<R, Decayed &, Args...>>>
    SmallCallable(Fn &&fn) {
        if constexpr (fits_inline<Decayed>()) {
            ::new (static_cast<void *>(storage_)) Decayed(std::forward<Fn>(fn));
        } else {
            auto *heap_ptr = new Decayed(std::forward<Fn>(fn));
            ::new (static_cast<void *>(storage_)) Decayed *(heap_ptr);
        }
        vtable_ = vtable_for<Decayed>();
    }

    SmallCallable(SmallCallable &&other) noexcept : vtable_(other.vtable_) {
        if (vtable_) {
            vtable_->move_construct(storage_, other.storage_);
            vtable_->destroy(other.storage_);
            other.vtable_ = nullptr;
        }
    }

    SmallCallable &operator=(SmallCallable &&other) noexcept {
        if (this != &other) {
            reset();
            if (other.vtable_) {
                vtable_ = other.vtable_;
                vtable_->move_construct(storage_, other.storage_);
                vtable_->destroy(other.storage_);
                other.vtable_ = nullptr;
            }
        }
        return *this;
    }

    SmallCallable(const SmallCallable &) = delete;
    SmallCallable &operator=(const SmallCallable &) = delete;

    ~SmallCallable() { reset(); }

    void reset() noexcept {
        if (vtable_) {
            vtable_->destroy(storage_);
            vtable_ = nullptr;
        }
    }

    explicit operator bool() const noexcept { return vtable_ != nullptr; }
    bool uses_heap() const noexcept { return vtable_ && vtable_->is_heap; }

    R operator()(Args... args) const {
        if (!vtable_) {
            throw std::bad_function_call();
        }
        return vtable_->invoke(const_cast<std::byte *>(storage_), std::forward<Args>(args)...);
    }

  private:
    alignas(std::max_align_t) std::byte storage_[BufferSize]{};
    const VTable *vtable_ = nullptr;
};

} // namespace accel

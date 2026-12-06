
#pragma once

#include <cassert>
#include <cstdlib>
#include <type_traits>

#ifndef LA_ASSUME
	#ifndef NDEBUG
		#define LA_ASSUME(expr) assert(expr)
	#else
		#if defined(__has_cpp_attribute) && !defined(__CUDACC__)
			#if __cplusplus >= 202302L && __has_cpp_attribute(assume) >= 202207L
				#define LA_ASSUME(expr) [[assume(expr)]]
			#endif
		#endif
		#ifndef LA_ASSUME
			#if defined(_MSC_VER) && !defined(__clang__) && !defined(__CUDACC__)
				#define LA_ASSUME(expr) __assume(expr)
			#elif (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
				#define LA_ASSUME(expr)                                                                                                                                                                \
					do                                                                                                                                                                                 \
					{                                                                                                                                                                                  \
						if (!(expr))                                                                                                                                                                   \
							__builtin_unreachable();                                                                                                                                                   \
					} while (false)
			#else
				#define LA_ASSUME(expr) static_cast<void>(0)
			#endif
		#endif
	#endif
#endif

#ifndef LA_FAIL
	#define LA_FAIL() assert(false)	   // LCOV_EXCL_LINE
#endif

#ifndef LA_CUDA_CHECK
	#define LA_CUDA_CHECK(expr)                                                                                                                                                                        \
		do                                                                                                                                                                                             \
		{                                                                                                                                                                                              \
			if (!(expr)) [[unlikely]]                                                                                                                                                                  \
				std::abort(); /* LCOV_EXCL_LINE */                                                                                                                                                     \
		} while (false)
#endif

#ifndef LA_ALWAYS_INLINE
	#if !defined(NDEBUG)
		#define LA_ALWAYS_INLINE		  inline
		#define LA_NOEXCEPT_ALWAYS_INLINE noexcept
	#elif defined(__clang__)
		#define LA_ALWAYS_INLINE		  __attribute__((__always_inline__)) inline
		#define LA_NOEXCEPT_ALWAYS_INLINE __attribute__((__always_inline__)) noexcept
	#elif defined(__GNUC__)
		#define LA_ALWAYS_INLINE		  __attribute__((__always_inline__)) inline
		#define LA_NOEXCEPT_ALWAYS_INLINE noexcept __attribute__((__always_inline__))
	#elif defined(_MSC_VER)
		#define LA_ALWAYS_INLINE		  __forceinline
		#define LA_NOEXCEPT_ALWAYS_INLINE noexcept [[msvc::forceinline]]
	#else
		#define LA_ALWAYS_INLINE		  inline
		#define LA_NOEXCEPT_ALWAYS_INLINE noexcept
	#endif
#endif

namespace detail
{
	template<class T>
	struct alwaysFalse: std::false_type
	{
	};
}	 // namespace detail

template<typename T>
constexpr void StaticAssertFail()
{
	static_assert(detail::alwaysFalse<T>::value);
}

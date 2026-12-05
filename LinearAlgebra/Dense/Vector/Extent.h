
#pragma once

#include "../../Utilities/Concepts.h"
#include "Utilities/Dimensions.h"

#include <cassert>
#include <cstddef>
#include <span>
#include <type_traits>

namespace la
{
	template<typename T>
	inline constexpr std::size_t staticExtent = []() consteval
	{
		using CleanT = std::remove_cvref_t<T>;
		if constexpr (requires { CleanT::StaticSize; })
			return CleanT::StaticSize == 0 ? Dynamic : CleanT::StaticSize;
		else
			return Dynamic;
	}();

	template<IsVector FirstVecT, IsVector... RestVecTs>
#ifndef NDEBUG
	[[nodiscard]] constexpr std::size_t CommonSize(const FirstVecT& first, const RestVecTs&... rest) noexcept
#else
	[[nodiscard]] constexpr std::size_t CommonSize(const FirstVecT& first, const RestVecTs&...) noexcept
#endif
	{
		if constexpr (sizeof...(RestVecTs) > 0)
		{
			constexpr auto checkStatic = []<typename A, typename B>() consteval
			{
				constexpr std::size_t sA = staticExtent<A>;
				constexpr std::size_t sB = staticExtent<B>;
				return sA == Dynamic || sB == Dynamic || sA == sB;
			};
			static_assert((checkStatic.template operator()<FirstVecT, RestVecTs>() && ...), "Static vector extents do not match");
		}

#ifndef NDEBUG
		if (!std::is_constant_evaluated())
			((LA_ASSUME(first.Size() == rest.Size())), ...);
#endif

		if constexpr (staticExtent<FirstVecT> != Dynamic)
			return staticExtent<FirstVecT>;
		else
		{
			std::size_t result = first.Size();
			((staticExtent<RestVecTs> != Dynamic ? (result = staticExtent<RestVecTs>, void()) : void()), ...);
			return result;
		}
	}
}	 // namespace la

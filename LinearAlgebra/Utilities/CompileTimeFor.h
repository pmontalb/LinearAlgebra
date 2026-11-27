#pragma once

#include <cstddef>
#include <utility>

namespace la
{
	namespace detail
	{
		template<std::size_t... IndicesT, typename FnT>
		__attribute__((__always_inline__)) constexpr void ForImpl(std::index_sequence<IndicesT...>, FnT&& fn) noexcept
		{
			(fn(std::integral_constant<std::size_t, IndicesT> {}), ...);
		}
	}	 // namespace detail

	template<std::size_t CountT, typename FnT>
	__attribute__((__always_inline__)) constexpr void For(FnT&& fn) noexcept
	{
		detail::ForImpl(std::make_index_sequence<CountT> {}, std::forward<FnT>(fn));
	}
}	 // namespace la

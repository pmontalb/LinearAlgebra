
#pragma once

#include <type_traits>

namespace detail
{
	template<class T> struct alwaysFalse : std::false_type {};
}

template<typename T>
constexpr void StaticAssertFail()
{
	static_assert(detail::alwaysFalse<T>::value);
}

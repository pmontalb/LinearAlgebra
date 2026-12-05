
#pragma once

#include "Utilities/Assert.h"
#include <iostream>

namespace la
{
	enum class MathDomain
	{
		Null,
		Int,
		Float,
		Double,
		UnsignedChar,
	};

	template<MathDomain>
	struct DomainTraits;

	template<>
	struct DomainTraits<MathDomain::Int>
	{
		using Type = int;
		static constexpr auto Domain = MathDomain::Int;
	};

	template<>
	struct DomainTraits<MathDomain::Float>
	{
		using Type = float;
		static constexpr auto Domain = MathDomain::Float;
	};

	template<>
	struct DomainTraits<MathDomain::Double>
	{
		using Type = double;
		static constexpr auto Domain = MathDomain::Double;
	};

	template<>
	struct DomainTraits<MathDomain::UnsignedChar>
	{
		using Type = unsigned char;
		static constexpr auto Domain = MathDomain::UnsignedChar;
	};

	template<typename T>
	struct DomainTypeTraits;

	template<>
	struct DomainTypeTraits<int>
	{
		using Type = int;
		static constexpr auto Domain = MathDomain::Int;
	};

	template<>
	struct DomainTypeTraits<float>
	{
		using Type = float;
		static constexpr auto Domain = MathDomain::Float;
	};

	template<>
	struct DomainTypeTraits<double>
	{
		using Type = double;
		static constexpr auto Domain = MathDomain::Double;
	};

	template<>
	struct DomainTypeTraits<unsigned char>
	{
		using Type = unsigned char;
		static constexpr auto Domain = MathDomain::UnsignedChar;
	};
}	 // namespace la

[[nodiscard]] inline std::ostream& operator<<(std::ostream& os, const la::MathDomain domain)
{
	switch (domain)
	{
		case la::MathDomain::Null:
			os << "Null";
			break;
		case la::MathDomain::Int:
			os << "Integer";
			break;
		case la::MathDomain::Float:
			os << "Float";
			break;
		case la::MathDomain::Double:
			os << "Double";
			break;
		case la::MathDomain::UnsignedChar:
			os << "Unsigned Char";
			break;
		// LCOV_EXCL_START
		default:
			os << "?";
			LA_FAIL();
			break;
		// LCOV_EXCL_STOP
	}
	return os;
}

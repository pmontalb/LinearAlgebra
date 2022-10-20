
#pragma once

#include "Enums/MathDomain.h"

#include "Utilities.h"

namespace la::device::cuda
{
	template<MathDomain DomainT>
	struct DeviceTraits;

	template<>
	struct DeviceTraits<MathDomain::Float>
	{
		static constexpr std::size_t nBlocks = 32;
		static constexpr std::size_t nThreadsPerBlock = 512;
	};
	template<>
	struct DeviceTraits<MathDomain::Int>: DeviceTraits<MathDomain::Float>
	{
	};
	template<>
	struct DeviceTraits<MathDomain::UnsignedChar>: DeviceTraits<MathDomain::Float>
	{
	};

	template<>
	struct DeviceTraits<MathDomain::Double>
	{
		static constexpr std::size_t nBlocks = 16;
		static constexpr std::size_t nThreadsPerBlock = 256;
	};
}

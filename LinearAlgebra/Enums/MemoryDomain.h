#pragma once

#include "Utilities/Assert.h"
#include <iostream>

namespace la
{
	enum class MemoryDomain
	{
		Host,
		Device
	};

	template<MemoryDomain DomainT>
	consteval bool OnHost() noexcept
	{
		return DomainT == MemoryDomain::Host;
	}

	template<MemoryDomain DomainT>
	consteval bool OnDevice() noexcept
	{
		return DomainT == MemoryDomain::Device;
	}

	template<MemoryDomain DomainT>
	consteval bool OnCpu() noexcept
	{
		return OnHost<DomainT>();
	}

	template<MemoryDomain DomainT>
	consteval bool OnGpu() noexcept
	{
		return OnDevice<DomainT>();
	}

#if defined(LA_USE_CUDA)
	inline constexpr auto defaultMemoryDomain = MemoryDomain::Device;
#else
	inline constexpr auto defaultMemoryDomain = MemoryDomain::Host;
#endif

	namespace host
	{
		inline constexpr auto defaultHostDomain = MemoryDomain::Host;
	}	 // namespace host

	namespace device
	{
#if defined(LA_USE_CUDA)
		inline constexpr auto defaultDeviceDomain = MemoryDomain::Device;
#else
		inline constexpr auto defaultDeviceDomain = MemoryDomain::Host;
#endif
	}	 // namespace device

	namespace cpu = host;
	namespace gpu = device;
}	 // namespace la

[[nodiscard]] inline std::ostream& operator<<(std::ostream& os, const la::MemoryDomain domain)
{
	switch (domain)
	{
		case la::MemoryDomain::Host:
			os << "Host";
			break;
		case la::MemoryDomain::Device:
			os << "Device";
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

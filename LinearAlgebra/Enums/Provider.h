
#pragma once

#include "Utilities/Assert.h"
#include <iostream>

namespace la
{
	enum class Provider
	{
		Null,
		Mkl,
		OpenBlas,
		Aocl,
		BlasLapack,
		cuBlas
	};

	template<Provider ProviderT>
	consteval bool OnHost() noexcept
	{
		switch (ProviderT)
		{
			case la::Provider::Mkl:
			case la::Provider::OpenBlas:
			case la::Provider::Aocl:
			case la::Provider::BlasLapack:
				return true;
			case la::Provider::cuBlas:
				return false;
			// LCOV_EXCL_START
			default:
				LA_FAIL();
				return true;
			// LCOV_EXCL_STOP
		}
	}
	template<Provider ProviderT>
	consteval bool OnDevice() noexcept
	{
		return !OnHost<ProviderT>();
	}

	template<Provider ProviderT>
	consteval bool OnCpu() noexcept
	{
		return OnHost<ProviderT>();
	}
	template<Provider ProviderT>
	consteval bool OnGpu() noexcept
	{
		return OnDevice<ProviderT>();
	}

#if defined(LA_USE_CUDA)
	inline constexpr auto defaultProvider = la::Provider::cuBlas;
#elif defined(LA_USE_MKL)
	inline constexpr auto defaultProvider = la::Provider::Mkl;
#elif defined(LA_USE_AOCL)
	inline constexpr auto defaultProvider = la::Provider::Aocl;
#elif defined(LA_USE_OPEN_BLAS)
	inline constexpr auto defaultProvider = la::Provider::OpenBlas;
#else
	inline constexpr auto defaultProvider = la::Provider::BlasLapack;
#endif

	namespace host
	{
#if defined(LA_USE_MKL)
		inline constexpr auto defaultHostProvider = la::Provider::Mkl;
#elif defined(LA_USE_AOCL)
		inline constexpr auto defaultHostProvider = la::Provider::Aocl;
#elif defined(LA_USE_OPEN_BLAS)
		inline constexpr auto defaultHostProvider = la::Provider::OpenBlas;
#else
		inline constexpr auto defaultHostProvider = la::Provider::BlasLapack;
#endif
	}	 // namespace host

	namespace device
	{
#if defined(LA_USE_CUDA)
		inline constexpr auto defaultDeviceProvider = la::Provider::cuBlas;
#else
		inline constexpr auto defaultDeviceProvider = la::host::defaultHostProvider;
#endif
	}	 // namespace device

	namespace cpu = host;
	namespace gpu = device;

}	 // namespace la

[[nodiscard]] inline std::ostream& operator<<(std::ostream& os, const la::Provider provider)
{
	switch (provider)
	{
		case la::Provider::Null:
			os << "Null";
			break;
		case la::Provider::Mkl:
			os << "Mkl";
			break;
		case la::Provider::OpenBlas:
			os << "OpenBlas";
			break;
		case la::Provider::Aocl:
			os << "AOCL";
			break;
		case la::Provider::BlasLapack:
			os << "Blas+Lapack";
			break;
		case la::Provider::cuBlas:
			os << "CUDA";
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

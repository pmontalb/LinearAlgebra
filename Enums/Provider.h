
#pragma once

#include <cassert>
#include <iostream>

namespace la
{
	enum class Provider
	{
		Null,
		Mkl,
		OpenBlas,
		Atlas,
		BlasLapack,
		cuBlas,
		clBlas
	};

	template<Provider ProviderT>
	constexpr bool OnHost() noexcept
	{
		switch (ProviderT)
		{
			case la::Provider::Mkl:
			case la::Provider::OpenBlas:
			case la::Provider::Atlas:
			case la::Provider::BlasLapack:
				return true;
			case la::Provider::cuBlas:
			case la::Provider::clBlas:
				return false;
			default:
				assert(false);
				return true;
		}
	}
	template<Provider ProviderT>
	constexpr bool OnDevice() noexcept
	{
		return !OnHost<ProviderT>();
	}

	template<Provider ProviderT>
	constexpr bool OnCpu() noexcept
	{
		return OnHost<ProviderT>();
	}
	template<Provider ProviderT>
	constexpr bool OnGpu() noexcept
	{
		return OnDevice<ProviderT>();
	}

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
		case la::Provider::Atlas:
			os << "ATLAS";
			break;
		case la::Provider::BlasLapack:
			os << "Blas+Lapack";
			break;
		case la::Provider::cuBlas:
			os << "CUDA";
			break;
		case la::Provider::clBlas:
			os << "OpenCL";
			break;
		default:
			os << "?";
			assert(false);
			break;
	}
	return os;
}

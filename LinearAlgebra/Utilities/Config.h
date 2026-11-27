#pragma once

#include "../IgnoreWarning.h"

__START_IGNORING_WARNINGS__
#ifdef LA_USE_OPENBLAS
	#include <cblas.h>
	#include <lapacke.h>
#endif
#ifdef LA_USE_MKL
	#include <mkl.h>
#endif
#ifdef LA_USE_AOCL
	#include <cblas.h>
	#include <lapacke.h>
#endif
#ifdef LA_USE_EIGEN
	#include <Eigen/Dense>
#endif
__STOP_IGNORING_WARNINGS__

namespace la::host::detail
{
	struct SingleThreadGuard
	{
		SingleThreadGuard() noexcept = default;
	};

	inline constexpr bool overrideLevel1 = true;
	inline constexpr bool overrideLevel2 = true;
	inline constexpr bool overrideLapack = true;
}	 // namespace la::host::detail

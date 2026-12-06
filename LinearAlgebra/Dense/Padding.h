#pragma once

#include "Enums/MemoryDomain.h"
#include "Utilities/Assert.h"
#include <Simd.h>

#include <cassert>
#include <cstddef>

namespace la
{
	template<bool Pad, typename T, MemoryDomain DomainT>
	[[nodiscard]] constexpr std::size_t Padded(const std::size_t unpadded) noexcept
	{
		LA_ASSUME(unpadded > 0);
		if constexpr (!Pad)
			return unpadded;

		constexpr std::size_t width = []()	  // LCOV_EXCL_LINE
		{
			if constexpr (OnDevice<DomainT>())
			{
				// 128-bit (LDG.E.128 / float4) CUDA & cuSPARSE DnVec alignment
				constexpr std::size_t deviceVectorAlignmentBytes = 16;
				if constexpr (sizeof(T) < deviceVectorAlignmentBytes)
					return deviceVectorAlignmentBytes / sizeof(T);
				else
					return 1;
			}
			else
				return simd::LaneCount<T>();
		}();

		return ((unpadded + width - 1) / width) * width;
	}
}	 // namespace la

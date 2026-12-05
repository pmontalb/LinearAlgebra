
#pragma once

#include <cassert>
#include <cstddef>
#include <limits>

namespace la
{
	inline constexpr std::size_t Dynamic = (std::numeric_limits<std::size_t>::max)();

	struct PaddedExtent
	{
		std::size_t count = 0;
	};

	struct MatrixPaddedShape
	{
		std::size_t rows = 0;
		std::size_t cols = 0;
	};

	struct TensorPaddedShape
	{
		std::size_t rows = 0;
		std::size_t cols = 0;
		std::size_t slices = 0;
	};

	namespace detail
	{
		template<std::size_t StaticValueT>
		struct ExtentStorage
		{
			constexpr ExtentStorage() noexcept = default;
#ifndef NDEBUG
			constexpr explicit ExtentStorage(const std::size_t value) noexcept { LA_ASSUME(value == StaticValueT); }
			[[nodiscard]] constexpr std::size_t Get() const noexcept { return StaticValueT; }
			constexpr void Set(const std::size_t value) const noexcept { LA_ASSUME(value == StaticValueT); }
#else
			constexpr explicit ExtentStorage(const std::size_t) noexcept {}
			[[nodiscard]] constexpr std::size_t Get() const noexcept { return StaticValueT; }
			constexpr void Set(const std::size_t) const noexcept {}
#endif
		};

		template<>
		struct ExtentStorage<Dynamic>
		{
			std::size_t value = 0;

			constexpr ExtentStorage() noexcept = default;
			constexpr explicit ExtentStorage(const std::size_t v) noexcept : value(v) {}
			[[nodiscard]] constexpr std::size_t Get() const noexcept { return value; }
			constexpr void Set(const std::size_t v) noexcept { value = v; }
		};

		[[nodiscard]] consteval bool IsValidStaticPadding(const std::size_t logical, const std::size_t padded) noexcept
		{
			if (padded == Dynamic)
				return true;
			if (logical == Dynamic)
				return false;
			return padded >= logical;
		}

		[[nodiscard]] consteval bool AreStaticExtentsCompatible(const std::size_t a, const std::size_t b) noexcept
		{
			return a == Dynamic || b == Dynamic || a == b;
		}

		[[nodiscard]] consteval std::size_t CommonStaticExtent(const std::size_t a, const std::size_t b) noexcept
		{
			if (a != Dynamic)
				return a;
			return b;
		}
	}	 // namespace detail
}	 // namespace la

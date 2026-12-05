#pragma once

#include "VectorBase.h"

#include <cassert>
#include <type_traits>

namespace la
{
	// Non-owning view over contiguous or strided 1D vector data. Use T = const U for read-only views.
	// Assignment (=) copies elements into the viewed storage (reference semantics); use Rebind(...) to re-seat.
	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	class VectorView: public VectorBase<VectorView<T, ProviderT, SizeT, StrideT>, T, ProviderT, SizeT, StrideT>
	{
	public:
		using VectorBaseType = VectorBase<VectorView<T, ProviderT, SizeT, StrideT>, T, ProviderT, SizeT, StrideT>;
		using ScalarType = typename VectorBaseType::ScalarType;
		static constexpr MathDomain Domain = VectorBaseType::Domain;
		static constexpr bool IsView = true;
		static constexpr bool IsMutable = VectorBaseType::IsMutable;
		static constexpr std::size_t StaticPaddedSize = SizeT;

		constexpr VectorView() noexcept = default;

		constexpr VectorView(T* const ptr, const std::size_t size, const std::size_t stride = (StrideT == Dynamic ? std::size_t { 1 } : StrideT)) noexcept
			: _size(size), _stride(stride), _data(ptr)
		{
			LA_ASSUME(stride >= 1);
		}

		template<std::size_t OtherSizeT, std::size_t OtherPaddedSizeT>
			requires (detail::AreStaticExtentsCompatible(SizeT, OtherSizeT) && (StrideT == 1 || StrideT == Dynamic))
		constexpr VectorView(Vector<ScalarType, ProviderT, OtherSizeT, OtherPaddedSizeT>& vec) noexcept
			: _size(vec.Size()), _stride(1), _data(vec.Data())
		{
		}

		template<std::size_t OtherSizeT, std::size_t OtherPaddedSizeT>
			requires (!IsMutable && detail::AreStaticExtentsCompatible(SizeT, OtherSizeT) && (StrideT == 1 || StrideT == Dynamic))
		constexpr VectorView(const Vector<ScalarType, ProviderT, OtherSizeT, OtherPaddedSizeT>& vec) noexcept
			: _size(vec.Size()), _stride(1), _data(vec.Data())
		{
		}

		template<typename OtherT, std::size_t OtherSizeT, std::size_t OtherStrideT>
			requires ((std::is_same_v<OtherT, T> || (!IsMutable && std::is_same_v<OtherT, ScalarType>)) && detail::AreStaticExtentsCompatible(SizeT, OtherSizeT)
					  && detail::AreStaticExtentsCompatible(StrideT, OtherStrideT))
		constexpr VectorView(const VectorView<OtherT, ProviderT, OtherSizeT, OtherStrideT>& other) noexcept
			: _size(other.Size()), _stride(other.Stride()), _data(other.Data())
		{
		}

		constexpr VectorView& operator=(const VectorView& rhs) noexcept
			requires IsMutable
		{
			return this->CopyFrom(rhs);
		}

		template<VectorExpression OtherVecT>
		constexpr VectorView& operator=(const OtherVecT& rhs) noexcept
			requires IsMutable
		{
			return this->CopyFrom(rhs);
		}

		constexpr VectorView& Rebind(const VectorView& target) noexcept
		{
			_size.Set(target.Size());
			_stride.Set(target.Stride());
			_data = target.Data();
			return *this;
		}

		template<typename OtherT, std::size_t OtherSizeT, std::size_t OtherStrideT>
			requires ((std::is_same_v<OtherT, T> || (!IsMutable && std::is_same_v<OtherT, ScalarType>)) && detail::AreStaticExtentsCompatible(SizeT, OtherSizeT)
					  && detail::AreStaticExtentsCompatible(StrideT, OtherStrideT))
		constexpr VectorView& Rebind(const VectorView<OtherT, ProviderT, OtherSizeT, OtherStrideT>& target) noexcept
		{
			_size.Set(target.Size());
			_stride.Set(target.Stride());
			_data = target.Data();
			return *this;
		}

	private:
		friend VectorBaseType;

		[[nodiscard]] constexpr const ScalarType* DataImpl() const noexcept { return _data; }
		[[nodiscard]] constexpr ScalarType* DataImpl() noexcept
			requires IsMutable
		{
			return _data;
		}
		[[nodiscard]] constexpr std::size_t SizeImpl() const noexcept { return _size.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedSizeImpl() const noexcept { return _size.Get(); }
		[[nodiscard]] constexpr std::size_t StrideImpl() const noexcept { return _stride.Get(); }

		[[no_unique_address]] detail::ExtentStorage<SizeT> _size {};
		[[no_unique_address]] detail::ExtentStorage<StrideT> _stride { []() constexpr
																		   {
																			   if constexpr (StrideT == Dynamic)
																				   return detail::ExtentStorage<Dynamic> { 1 };
																			   else
																				   return detail::ExtentStorage<StrideT> {};
																		   }() };
		T* _data = nullptr;
	};
}	 // namespace la

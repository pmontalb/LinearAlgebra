
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <type_traits>

namespace la
{
	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<T, ProviderT, SizeT, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::View() noexcept
		requires IsMutable
	{
		return VectorView<ValueType, ProviderT, SizeT, StrideT>(Data(), Size(), Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<const std::remove_const_t<T>, ProviderT, SizeT, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::View() const noexcept
	{
		return VectorView<const ScalarType, ProviderT, SizeT, StrideT>(Data(), Size(), Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<const std::remove_const_t<T>, ProviderT, SizeT, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ConstView() const noexcept
	{
		return View();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<T, ProviderT, Dynamic, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::SubVector(const std::size_t offset, const std::size_t count) noexcept
		requires IsMutable
	{
		LA_ASSUME(offset + count <= Size());
		return VectorView<ValueType, ProviderT, Dynamic, StrideT>(Data() + offset * Stride(), count, Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<const std::remove_const_t<T>, ProviderT, Dynamic, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::SubVector(const std::size_t offset,
																																				   const std::size_t count) const noexcept
	{
		LA_ASSUME(offset + count <= Size());
		return VectorView<const ScalarType, ProviderT, Dynamic, StrideT>(Data() + offset * Stride(), count, Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<std::size_t SubSizeT>
	constexpr VectorView<T, ProviderT, SubSizeT, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::SubVector(const std::size_t offset) noexcept
		requires IsMutable
	{
		static_assert(SubSizeT != Dynamic, "Use SubVector(offset, count) for dynamic subvector sizes");
		LA_ASSUME(offset + SubSizeT <= Size());
		return VectorView<ValueType, ProviderT, SubSizeT, StrideT>(Data() + offset * Stride(), SubSizeT, Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<std::size_t SubSizeT>
	constexpr VectorView<const std::remove_const_t<T>, ProviderT, SubSizeT, StrideT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::SubVector(const std::size_t offset) const noexcept
	{
		static_assert(SubSizeT != Dynamic, "Use SubVector(offset, count) for dynamic subvector sizes");
		LA_ASSUME(offset + SubSizeT <= Size());
		return VectorView<const ScalarType, ProviderT, SubSizeT, StrideT>(Data() + offset * Stride(), SubSizeT, Stride());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	std::vector<typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Get() const noexcept
	{
		std::vector<ScalarType> ret;
		if (Empty())
			return ret;

		if (IsContiguous())
		{
			ret.resize(Size());
			la::routines::Copy<ProviderT>(ret.data(), Data(), Size());
			return ret;
		}

		ret.resize(Size());
		if constexpr (OnHost<ProviderT>())
		{
			host::kernel::Copy(ret.data(), Data(), Size(), 1, Stride());
		}
		else
		{
			const std::size_t stride = Stride();
			const std::size_t spanSize = (Size() - 1) * stride + 1;
			std::vector<ScalarType> span(spanSize);
			la::routines::Copy<ProviderT>(span.data(), Data(), spanSize);
			for (std::size_t i = 0; i < Size(); ++i)
				ret[i] = span[i * stride];
		}
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	constexpr DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::CopyFrom(const OtherVecT& rhs) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT, "Cannot CopyFrom across different providers");
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>, "ScalarType mismatch in CopyFrom");
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize), "Static vector sizes do not match");
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return Self();

		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1 && OtherType::StaticStride == 1)
				host::kernel::Copy(Data(), rhs.Data(), Size());
			else if constexpr ((StrideT != Dynamic && StrideT > 1) || (OtherType::StaticStride != Dynamic && OtherType::StaticStride > 1))
				host::kernel::Copy(Data(), rhs.Data(), Size(), Stride(), rhs.Stride());
			else if (Stride() == 1 && rhs.Stride() == 1)
				host::kernel::Copy(Data(), rhs.Data(), Size());
			else
				host::kernel::Copy(Data(), rhs.Data(), Size(), Stride(), rhs.Stride());
		}
		else
		{
			if (IsContiguous() && rhs.IsContiguous())
			{
				la::routines::Copy<ProviderT>(Data(), rhs.Data(), Size());
			}
			else if (!rhs.IsContiguous() && IsContiguous())
			{
				const auto hostVec = rhs.Get();
				la::routines::Copy<ProviderT>(Data(), hostVec.data(), Size());
			}
			else if (rhs.IsContiguous() && !IsContiguous())
			{
				auto hostVec = rhs.Get();
				const auto stride = Stride();
				for (std::size_t i = 0; i < Size(); ++i)
					la::routines::Copy<ProviderT>(Data() + i * stride, &hostVec[i], 1);
			}
			else
			{
				const Vector<ScalarType, ProviderT> tmp(rhs);
				CopyFrom(tmp);
			}
		}

		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::CopyFrom(const std::vector<ScalarType>& rhs) noexcept
		requires IsMutable
	{
		LA_ASSUME(Size() == rhs.size());
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			la::routines::Copy<ProviderT>(Data(), rhs.data(), Size());
		}
		else if constexpr (OnHost<ProviderT>())
		{
			host::kernel::Copy(Data(), rhs.data(), Size(), Stride(), 1);
		}
		else
		{
			const Vector<ScalarType, ProviderT> tmp(rhs);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Fill(const ScalarType value) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
			la::routines::Fill<ProviderT>(Data(), value, Size());
		else if constexpr (OnHost<ProviderT>())
			host::kernel::Fill(Data(), value, Size(), Stride());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(Size(), value);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ZeroPadding() noexcept
		requires IsMutable
	{
		if (!IsPadded() || Data() == nullptr)
			return Self();

		const std::size_t padCount = PaddingSize();
		la::routines::Zero<ProviderT>(Data() + Size(), padCount);
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Reciprocal() noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				host::kernel::Reciprocal(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				host::kernel::Reciprocal(Data(), Size(), Stride());
			else if (Stride() == 1)
				host::kernel::Reciprocal(Data(), Size());
			else
				host::kernel::Reciprocal(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			la::routines::Reciprocal<ProviderT>(Data(), Size());
		else
		{
			Vector<ScalarType, ProviderT> tmp(*this);
			tmp.Reciprocal();
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::LinSpace(const ScalarType x0, const ScalarType x1) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				host::kernel::LinSpace(Data(), x0, x1, Size());
			else if constexpr (StrideT != Dynamic)
				host::kernel::LinSpace(Data(), x0, x1, Size(), Stride());
			else if (Stride() == 1)
				host::kernel::LinSpace(Data(), x0, x1, Size());
			else
				host::kernel::LinSpace(Data(), x0, x1, Size(), Stride());
		}
		else if (IsContiguous())
			la::routines::LinSpace<ProviderT>(Data(), x0, x1, Size());
		else
		{
			Vector<ScalarType, ProviderT> tmp(Size());
			tmp.LinSpace(x0, x1);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::RandomUniform(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			la::routines::RandUniform<ProviderT>(Data(), Size(), seed);
		}
		else
		{
			Vector<ScalarType, ProviderT> tmp(Size());
			tmp.RandomUniform(seed);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::RandomGaussian(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			la::routines::RandNormal<ProviderT>(Data(), Size(), seed);
		}
		else
		{
			Vector<ScalarType, ProviderT> tmp(Size());
			tmp.RandomGaussian(seed);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::RandomShuffle(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			la::routines::RandShuffle<ProviderT>(Data(), Size(), seed);
		}
		else
		{
			Vector<ScalarType, ProviderT> tmp(*this);
			tmp.RandomShuffle(seed);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::RandomShufflePair(OtherVecT& other, const unsigned seed) noexcept
		requires (IsMutable && std::remove_cvref_t<OtherVecT>::IsMutable)
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		LA_ASSUME(Size() == other.Size());

		if (Empty())
			return Self();

		if (IsContiguous() && other.IsContiguous())
		{
			la::routines::RandShufflePair<ProviderT>(Data(), other.Data(), Size(), seed);
		}
		else
		{
			Vector<ScalarType, ProviderT> tmpSelf(*this);
			Vector<ScalarType, ProviderT> tmpOther(other);
			tmpSelf.RandomShufflePair(tmpOther, seed);
			CopyFrom(tmpSelf);
			other.CopyFrom(tmpOther);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	Vector<std::remove_const_t<T>, ProviderT, detail::CommonStaticExtent(SizeT, std::remove_cvref_t<OtherVecT>::StaticSize)>
	VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Add(const OtherVecT& rhs, const ScalarType alpha) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		static constexpr std::size_t OutSizeT = detail::CommonStaticExtent(SizeT, OtherType::StaticSize);
		Vector<ScalarType, ProviderT, OutSizeT> ret(*this);
		if (!Empty())
			ret.AddEqual(rhs, alpha);

		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AddEqual(const OtherVecT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return Self();

		la::ScaledMultiplyAddEqual(Self(), rhs, alpha);
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Scale(const ScalarType alpha) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		la::Scale(Self(), alpha);
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	DerivedT& VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ElementWiseProduct(const OtherVecT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return Self();

		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1 && OtherType::StaticStride == 1)
				host::kernel::HadamardProduct(Data(), rhs.Data(), alpha, Size());
			else if constexpr ((StrideT != Dynamic && StrideT > 1) || (OtherType::StaticStride != Dynamic && OtherType::StaticStride > 1))
				host::kernel::HadamardProduct(Data(), rhs.Data(), alpha, Size(), Stride(), rhs.Stride());
			else if (Stride() == 1 && rhs.Stride() == 1)
				host::kernel::HadamardProduct(Data(), rhs.Data(), alpha, Size());
			else
				host::kernel::HadamardProduct(Data(), rhs.Data(), alpha, Size(), Stride(), rhs.Stride());
		}
		else if (IsContiguous() && rhs.IsContiguous())
		{
			la::routines::HadamardProduct<ProviderT>(Data(), rhs.Data(), Size(), alpha);
		}
		else
		{
			Vector<ScalarType, ProviderT> lhsContig(*this);
			const Vector<ScalarType, ProviderT> rhsContig(rhs);
			lhsContig.ElementWiseProduct(rhsContig, alpha);
			CopyFrom(lhsContig);
		}
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Dot(const OtherVecT& rhs) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return ScalarType(0);

		return la::Dot(Self(), rhs);
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::EuclideanNorm() const noexcept
	{
		if (Empty())
			return ScalarType(0);

		return la::EuclideanNorm(Self());
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	int VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AbsoluteMinimumIndex() const noexcept
	{
		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				return host::kernel::AbsoluteMinimumIndex(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				return host::kernel::AbsoluteMinimumIndex(Data(), Size(), Stride());
			else if (Stride() == 1)
				return host::kernel::AbsoluteMinimumIndex(Data(), Size());
			else
				return host::kernel::AbsoluteMinimumIndex(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			return la::routines::ArgAbsMin<ProviderT>(Data(), Size(), Stride());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(*this);
			return tmp.AbsoluteMinimumIndex();
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	int VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AbsoluteMaximumIndex() const noexcept
	{
		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				return host::kernel::AbsoluteMaximumIndex(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				return host::kernel::AbsoluteMaximumIndex(Data(), Size(), Stride());
			else if (Stride() == 1)
				return host::kernel::AbsoluteMaximumIndex(Data(), Size());
			else
				return host::kernel::AbsoluteMaximumIndex(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			return la::routines::ArgAbsMax<ProviderT>(Data(), Size(), Stride());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(*this);
			return tmp.AbsoluteMaximumIndex();
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AbsoluteMinimum() const noexcept
	{
		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				return host::kernel::AbsoluteMinimum(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				return host::kernel::AbsoluteMinimum(Data(), Size(), Stride());
			else if (Stride() == 1)
				return host::kernel::AbsoluteMinimum(Data(), Size());
			else
				return host::kernel::AbsoluteMinimum(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			return la::routines::AbsMin<ProviderT>(Data(), Size());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(*this);
			return tmp.AbsoluteMinimum();
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::AbsoluteMaximum() const noexcept
	{
		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				return host::kernel::AbsoluteMaximum(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				return host::kernel::AbsoluteMaximum(Data(), Size(), Stride());
			else if (Stride() == 1)
				return host::kernel::AbsoluteMaximum(Data(), Size());
			else
				return host::kernel::AbsoluteMaximum(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			return la::routines::AbsMax<ProviderT>(Data(), Size());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(*this);
			return tmp.AbsoluteMaximum();
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Minimum() const noexcept
	{
		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				return host::kernel::Minimum(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				return host::kernel::Minimum(Data(), Size(), Stride());
			else if (Stride() == 1)
				return host::kernel::Minimum(Data(), Size());
			else
				return host::kernel::Minimum(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			return la::routines::Min<ProviderT>(Data(), Size());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(*this);
			return tmp.Minimum();
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Maximum() const noexcept
	{
		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				return host::kernel::Maximum(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				return host::kernel::Maximum(Data(), Size(), Stride());
			else if (Stride() == 1)
				return host::kernel::Maximum(Data(), Size());
			else
				return host::kernel::Maximum(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			return la::routines::Max<ProviderT>(Data(), Size());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(*this);
			return tmp.Maximum();
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::Sum() const noexcept
	{
		if (Empty())
			return ScalarType(0);

		if constexpr (OnHost<ProviderT>())
		{
			if constexpr (StrideT == 1)
				return host::kernel::Sum(Data(), Size());
			else if constexpr (StrideT != Dynamic)
				return host::kernel::Sum(Data(), Size(), Stride());
			else if (Stride() == 1)
				return host::kernel::Sum(Data(), Size());
			else
				return host::kernel::Sum(Data(), Size(), Stride());
		}
		else if (IsContiguous())
			return la::routines::Sum<ProviderT>(Data(), Size());
		else
		{
			const Vector<ScalarType, ProviderT> tmp(*this);
			return tmp.Sum();
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	auto VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::operator+(const OtherVecT& rhs) const noexcept
	{
		return Add(rhs, ScalarType(1));
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	auto VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::operator-(const OtherVecT& rhs) const noexcept
	{
		return Add(rhs, ScalarType(-1));
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	Vector<std::remove_const_t<T>, ProviderT, detail::CommonStaticExtent(SizeT, std::remove_cvref_t<OtherVecT>::StaticSize)>
	VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::operator%(const OtherVecT& rhs) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		static constexpr std::size_t OutSizeT = detail::CommonStaticExtent(SizeT, OtherType::StaticSize);
		Vector<ScalarType, ProviderT, OutSizeT> ret(*this);
		ret.ElementWiseProduct(rhs, ScalarType(1));
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	Vector<std::remove_const_t<T>, ProviderT, SizeT> VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::operator*(const ScalarType rhs) const noexcept
	{
		Vector<ScalarType, ProviderT, SizeT> ret(*this);
		ret.Scale(rhs);
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	void VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::ToBinaryFile(const std::filesystem::path& file, const bool compressed, const std::string& mode) const noexcept
	{
		const auto v = Get();
		if (!compressed)
			npypp::Save(file.c_str(), v, { Size() }, mode);
		else
			npypp::SaveCompressed(file.c_str(), v, { Size() }, mode);
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	void VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>::FromBinaryFile(const std::filesystem::path& file, const bool compressed, const bool useMemoryMapping) noexcept
		requires IsMutable
	{
		npypp::MultiDimensionalArray<ScalarType> loaded;
		if (!compressed)
			loaded = npypp::LoadFull<ScalarType>(file.c_str(), useMemoryMapping);
		else
			loaded = npypp::LoadCompressedFull<ScalarType>(file.c_str()).begin()->second;

		LA_ASSUME(loaded.shape.size() == 1);
		if constexpr (DerivedT::IsView || SizeT != Dynamic)
		{
			LA_ASSUME(Size() == loaded.shape[0]);
			CopyFrom(loaded.data);
		}
		else
		{
			Self() = DerivedT(loaded.data);
		}
	}
}	 // namespace la

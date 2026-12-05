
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
	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<T, DomainT, SizeT, StrideT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::View() noexcept
		requires IsMutable
	{
		return VectorView<ValueType, DomainT, SizeT, StrideT>(Data(), Size(), Stride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, SizeT, StrideT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::View() const noexcept
	{
		return VectorView<const ScalarType, DomainT, SizeT, StrideT>(Data(), Size(), Stride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, SizeT, StrideT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ConstView() const noexcept
	{
		return View();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<T, DomainT, Dynamic, StrideT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::SubVector(const std::size_t offset, const std::size_t count) noexcept
		requires IsMutable
	{
		LA_ASSUME(offset + count <= Size());
		return VectorView<ValueType, DomainT, Dynamic, StrideT>(Data() + offset * Stride(), count, Stride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, Dynamic, StrideT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::SubVector(const std::size_t offset,
																																				   const std::size_t count) const noexcept
	{
		LA_ASSUME(offset + count <= Size());
		return VectorView<const ScalarType, DomainT, Dynamic, StrideT>(Data() + offset * Stride(), count, Stride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<std::size_t SubSizeT>
	constexpr VectorView<T, DomainT, SubSizeT, StrideT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::SubVector(const std::size_t offset) noexcept
		requires IsMutable
	{
		static_assert(SubSizeT != Dynamic, "Use SubVector(offset, count) for dynamic subvector sizes");
		LA_ASSUME(offset + SubSizeT <= Size());
		return VectorView<ValueType, DomainT, SubSizeT, StrideT>(Data() + offset * Stride(), SubSizeT, Stride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<std::size_t SubSizeT>
	constexpr VectorView<const std::remove_const_t<T>, DomainT, SubSizeT, StrideT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::SubVector(const std::size_t offset) const noexcept
	{
		static_assert(SubSizeT != Dynamic, "Use SubVector(offset, count) for dynamic subvector sizes");
		LA_ASSUME(offset + SubSizeT <= Size());
		return VectorView<const ScalarType, DomainT, SubSizeT, StrideT>(Data() + offset * Stride(), SubSizeT, Stride());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	std::vector<typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Get() const noexcept
	{
		std::vector<ScalarType> ret;
		if (Empty())
			return ret;

		if (IsContiguous())
		{
			ret.resize(Size());
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Copy(ret.data(), Data(), Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::Copy(ret.data(), Data(), Size()));
			return ret;
		}

		ret.resize(Size());
		if constexpr (OnHost<DomainT>())
		{
			host::kernel::Copy(ret.data(), Data(), Size(), 1, Stride());
		}
		else
		{
			const std::size_t stride = Stride();
			const std::size_t spanSize = (Size() - 1) * stride + 1;
			std::vector<ScalarType> span(spanSize);
			LA_CUDA_CHECK(la::routines::cuda::Copy(span.data(), Data(), spanSize));
			for (std::size_t i = 0; i < Size(); ++i)
				ret[i] = span[i * stride];
		}
		return ret;	 // LCOV_EXCL_LINE
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	constexpr DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::CopyFrom(const OtherVecT& rhs) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::DomainValue == DomainT, "Cannot CopyFrom across different memory domains");
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>, "ScalarType mismatch in CopyFrom");
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize), "Static vector sizes do not match");
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return Self();

		if constexpr (OnHost<DomainT>())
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
				LA_CUDA_CHECK(la::routines::cuda::Copy(Data(), rhs.Data(), Size()));
			}
			else if (!rhs.IsContiguous() && IsContiguous())
			{
				const auto hostVec = rhs.Get();
				LA_CUDA_CHECK(la::routines::cuda::Copy(Data(), hostVec.data(), Size()));
			}
			else if (rhs.IsContiguous() && !IsContiguous())
			{
				auto hostVec = rhs.Get();
				const auto stride = Stride();
				for (std::size_t i = 0; i < Size(); ++i)
					LA_CUDA_CHECK(la::routines::cuda::Copy(Data() + i * stride, &hostVec[i], 1));
			}
			else
			{
				const Vector<ScalarType, DomainT> tmp(rhs);
				CopyFrom(tmp);
			}
		}

		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::CopyFrom(const std::vector<ScalarType>& rhs) noexcept
		requires IsMutable
	{
		LA_ASSUME(Size() == rhs.size());
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Copy(Data(), rhs.data(), Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::Copy(Data(), rhs.data(), Size()));
		}
		else if constexpr (OnHost<DomainT>())
		{
			host::kernel::Copy(Data(), rhs.data(), Size(), Stride(), 1);
		}
		else
		{
			const Vector<ScalarType, DomainT> tmp(rhs);
			CopyFrom(tmp);
		}
		return Self();	 // LCOV_EXCL_LINE
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Fill(const ScalarType value) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::Fill(Data(), value, Size());
			else
				LA_CUDA_CHECK(la::routines::cuda::Fill(Data(), value, Size()));
		}
		else if constexpr (OnHost<DomainT>())
			host::kernel::Fill(Data(), value, Size(), Stride());
		else
		{
			const Vector<ScalarType, DomainT> tmp(Size(), value);
			CopyFrom(tmp);
		}
		return Self();	 // LCOV_EXCL_LINE
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ZeroPadding() noexcept
		requires IsMutable
	{
		if (!IsPadded() || Data() == nullptr)
			return Self();

		const std::size_t padCount = PaddingSize();
		if constexpr (OnHost<DomainT>())
			la::host::kernel::Zero(Data() + Size(), padCount);
		else
			LA_CUDA_CHECK(la::routines::cuda::Zero(Data() + Size(), padCount));
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Reciprocal() noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if constexpr (OnHost<DomainT>())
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
			LA_CUDA_CHECK(la::routines::cuda::Reciprocal(Data(), Size()));
		else
		{
			Vector<ScalarType, DomainT> tmp(*this);
			tmp.Reciprocal();
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	constexpr DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::LinSpace(const ScalarType x0, const ScalarType x1) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if constexpr (OnHost<DomainT>())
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
			LA_CUDA_CHECK(la::routines::cuda::LinSpace(Data(), x0, x1, Size()));
		else
		{
			Vector<ScalarType, DomainT> tmp(Size());
			tmp.LinSpace(x0, x1);
			CopyFrom(tmp);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::RandomUniform(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::RandUniform(Data(), Size(), seed);
			else
				LA_CUDA_CHECK(la::routines::cuda::RandUniform(Data(), Size(), seed));
		}
		else
		{
			Vector<ScalarType, DomainT> tmp(Size());
			tmp.RandomUniform(seed);
			CopyFrom(tmp);
		}
		return Self();	 // LCOV_EXCL_LINE
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::RandomGaussian(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::RandNormal(Data(), Size(), seed);
			else
				LA_CUDA_CHECK(la::routines::cuda::RandNormal(Data(), Size(), seed));
		}
		else
		{
			Vector<ScalarType, DomainT> tmp(Size());
			tmp.RandomGaussian(seed);
			CopyFrom(tmp);
		}
		return Self();	 // LCOV_EXCL_LINE
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::RandomShuffle(const unsigned seed) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		if (IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::RandShuffle(Data(), Size(), seed);
			else
				LA_CUDA_CHECK(la::routines::cuda::RandShuffle(Data(), Size(), seed));
		}
		else
		{
			Vector<ScalarType, DomainT> tmp(*this);
			tmp.RandomShuffle(seed);
			CopyFrom(tmp);
		}
		return Self();	 // LCOV_EXCL_LINE
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::RandomShufflePair(OtherVecT& other, const unsigned seed) noexcept
		requires (IsMutable && std::remove_cvref_t<OtherVecT>::IsMutable)
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		LA_ASSUME(Size() == other.Size());

		if (Empty())
			return Self();

		if (IsContiguous() && other.IsContiguous())
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::RandShufflePair(Data(), other.Data(), Size(), seed);
			else
				LA_CUDA_CHECK(la::routines::cuda::RandShufflePair(Data(), other.Data(), Size(), seed));
		}
		else
		{
			Vector<ScalarType, DomainT> tmpSelf(*this);
			Vector<ScalarType, DomainT> tmpOther(other);
			tmpSelf.RandomShufflePair(tmpOther, seed);
			CopyFrom(tmpSelf);
			other.CopyFrom(tmpOther);
		}
		return Self();	 // LCOV_EXCL_LINE
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	Vector<std::remove_const_t<T>, DomainT, detail::CommonStaticExtent(SizeT, std::remove_cvref_t<OtherVecT>::StaticSize)>
	VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Add(const OtherVecT& rhs, const ScalarType alpha) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		static constexpr std::size_t OutSizeT = detail::CommonStaticExtent(SizeT, OtherType::StaticSize);
		Vector<ScalarType, DomainT, OutSizeT> ret(*this);
		if (!Empty())
			ret.AddEqual(rhs, alpha);

		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::AddEqual(const OtherVecT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return Self();

		la::ScaledMultiplyAddEqual(Self(), rhs, alpha);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Scale(const ScalarType alpha) noexcept
		requires IsMutable
	{
		if (Empty())
			return Self();

		la::Scale(Self(), alpha);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	DerivedT& VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ElementWiseProduct(const OtherVecT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return Self();

		if constexpr (OnHost<DomainT>())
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
			LA_CUDA_CHECK(la::routines::cuda::HadamardProduct(Data(), rhs.Data(), Size(), alpha));
		}
		else
		{
			Vector<ScalarType, DomainT> lhsContig(*this);
			const Vector<ScalarType, DomainT> rhsContig(rhs);
			lhsContig.ElementWiseProduct(rhsContig, alpha);
			CopyFrom(lhsContig);
		}
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Dot(const OtherVecT& rhs) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		if (Empty())
			return ScalarType(0);

		return la::Dot(Self(), rhs);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::EuclideanNorm() const noexcept
	{
		if (Empty())
			return ScalarType(0);

		return la::EuclideanNorm(Self());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	int VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::AbsoluteMinimumIndex() const noexcept
	{
		if constexpr (OnHost<DomainT>())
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
			{
				int res = -1;
				LA_CUDA_CHECK(la::routines::cuda::ArgAbsMin(res, Data(), Size(), Stride()));
				return res;
			}
		else
		{
			const Vector<ScalarType, DomainT> tmp(*this);
			return tmp.AbsoluteMinimumIndex();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	int VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::AbsoluteMaximumIndex() const noexcept
	{
		if constexpr (OnHost<DomainT>())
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
			{
				int res = -1;
				LA_CUDA_CHECK(la::routines::cuda::ArgAbsMax(res, Data(), Size(), Stride()));
				return res;
			}
		else
		{
			const Vector<ScalarType, DomainT> tmp(*this);
			return tmp.AbsoluteMaximumIndex();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::AbsoluteMinimum() const noexcept
	{
		if constexpr (OnHost<DomainT>())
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
			{
				ScalarType res {};
				LA_CUDA_CHECK(la::routines::cuda::AbsMin(res, Data(), Size()));
				return res;
			}
		else
		{
			const Vector<ScalarType, DomainT> tmp(*this);
			return tmp.AbsoluteMinimum();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::AbsoluteMaximum() const noexcept
	{
		if constexpr (OnHost<DomainT>())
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
			{
				ScalarType res {};
				LA_CUDA_CHECK(la::routines::cuda::AbsMax(res, Data(), Size()));
				return res;
			}
		else
		{
			const Vector<ScalarType, DomainT> tmp(*this);
			return tmp.AbsoluteMaximum();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Minimum() const noexcept
	{
		if constexpr (OnHost<DomainT>())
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
			{
				ScalarType res {};
				LA_CUDA_CHECK(la::routines::cuda::Min(res, Data(), Size()));
				return res;
			}
		else
		{
			const Vector<ScalarType, DomainT> tmp(*this);
			return tmp.Minimum();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Maximum() const noexcept
	{
		if constexpr (OnHost<DomainT>())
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
			{
				ScalarType res {};
				LA_CUDA_CHECK(la::routines::cuda::Max(res, Data(), Size()));
				return res;
			}
		else
		{
			const Vector<ScalarType, DomainT> tmp(*this);
			return tmp.Maximum();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	typename VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ScalarType VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::Sum() const noexcept
	{
		if (Empty())
			return ScalarType(0);

		if constexpr (OnHost<DomainT>())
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
			{
				ScalarType res {};
				LA_CUDA_CHECK(la::routines::cuda::Sum(res, Data(), Size()));
				return res;
			}
		else
		{
			const Vector<ScalarType, DomainT> tmp(*this);
			return tmp.Sum();
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	auto VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::operator+(const OtherVecT& rhs) const noexcept
	{
		return Add(rhs, ScalarType(1));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	auto VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::operator-(const OtherVecT& rhs) const noexcept
	{
		return Add(rhs, ScalarType(-1));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	template<VectorExpression OtherVecT>
	Vector<std::remove_const_t<T>, DomainT, detail::CommonStaticExtent(SizeT, std::remove_cvref_t<OtherVecT>::StaticSize)>
	VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::operator%(const OtherVecT& rhs) const noexcept
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::DomainValue == DomainT);
		static_assert(std::is_same_v<typename OtherType::ScalarType, ScalarType>);
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize));
		LA_ASSUME(Size() == rhs.Size());

		static constexpr std::size_t OutSizeT = detail::CommonStaticExtent(SizeT, OtherType::StaticSize);
		Vector<ScalarType, DomainT, OutSizeT> ret(*this);
		ret.ElementWiseProduct(rhs, ScalarType(1));
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	Vector<std::remove_const_t<T>, DomainT, SizeT> VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::operator*(const ScalarType rhs) const noexcept
	{
		Vector<ScalarType, DomainT, SizeT> ret(*this);
		ret.Scale(rhs);
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	void VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::ToBinaryFile(const std::filesystem::path& file, const bool compressed, const std::string& mode) const noexcept
	{
		const auto v = Get();
		if (!compressed)
			npypp::Save(file.c_str(), v, { Size() }, mode);
		else
			npypp::SaveCompressed(file.c_str(), v, { Size() }, mode);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT, std::size_t SizeT, std::size_t StrideT>
	void VectorBase<DerivedT, T, DomainT, SizeT, StrideT>::FromBinaryFile(const std::filesystem::path& file, const bool compressed, const bool useMemoryMapping) noexcept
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

#pragma once

#include <algorithm>
#include <cassert>
#include <utility>

namespace la
{
	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	void Vector<T, ProviderT, SizeT, PaddedSizeT>::AllocatePadded(const std::size_t logicalSize, const std::size_t paddedSize) noexcept
	{
		assert(paddedSize >= logicalSize);
		_size.Set(logicalSize);
		_paddedSize.Set(paddedSize);
		if constexpr (UseStaticStorage)
		{
			assert(paddedSize <= StaticCapacity);
			if (paddedSize > 0)
				this->ZeroPadding();
		}
		else
		{
			_storage.Allocate(paddedSize);
			if (paddedSize > 0)
				this->ZeroPadding();
		}
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	void Vector<T, ProviderT, SizeT, PaddedSizeT>::Deallocate() noexcept
	{
		if constexpr (!UseStaticStorage)
			_storage.Deallocate();
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector() noexcept
	{
		if constexpr (SizeT != Dynamic)
			AllocatePadded(SizeT, DefaultStaticPaddedSize());
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const std::size_t size) noexcept
	{
		if constexpr (SizeT != Dynamic)
			assert(size == SizeT);
		const std::size_t padded = (PaddedSizeT != Dynamic) ? PaddedSizeT : (size == 0 ? std::size_t { 0 } : Padded<true, T, ProviderT>(size));
		AllocatePadded(size, padded);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const std::size_t size, const T value) noexcept : Vector(size)
	{
		this->Fill(value);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const PaddedExtent paddedExtent) noexcept
		requires (SizeT != Dynamic)
	{
		if constexpr (PaddedSizeT != Dynamic)
			assert(paddedExtent.count == PaddedSizeT);
		assert(paddedExtent.count >= SizeT);
		AllocatePadded(SizeT, paddedExtent.count);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const std::size_t size, const PaddedExtent paddedExtent) noexcept
	{
		if constexpr (SizeT != Dynamic)
			assert(size == SizeT);
		if constexpr (PaddedSizeT != Dynamic)
			assert(paddedExtent.count == PaddedSizeT);
		assert(paddedExtent.count >= size);
		AllocatePadded(size, paddedExtent.count);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const std::size_t size, const T value, const PaddedExtent paddedExtent) noexcept : Vector(size, paddedExtent)
	{
		this->Fill(value);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const Vector& rhs) noexcept
	{
		AllocatePadded(rhs.Size(), rhs.PaddedSize());
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(Vector&& rhs) noexcept : _size(rhs._size), _paddedSize(rhs._paddedSize), _storage(rhs._storage)
	{
		if constexpr (!UseStaticStorage)
			rhs._storage.ptr = nullptr;
		if constexpr (SizeT == Dynamic)
			rhs._size.Set(0);
		if constexpr (PaddedSizeT == Dynamic)
			rhs._paddedSize.Set(0);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	template<VectorExpression OtherVecT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const OtherVecT& rhs) noexcept
	{
		using OtherType = std::remove_cvref_t<OtherVecT>;
		static_assert(OtherType::ProviderValue == ProviderT, "Cannot construct Vector across different providers");
		static_assert(std::is_same_v<typename OtherType::ScalarType, T>, "ScalarType mismatch");
		static_assert(detail::AreStaticExtentsCompatible(SizeT, OtherType::StaticSize), "Incompatible static vector sizes");

		const std::size_t padded = (PaddedSizeT != Dynamic) ? PaddedSizeT : (rhs.Size() == 0 ? std::size_t { 0 } : Padded<true, T, ProviderT>(rhs.Size()));
		AllocatePadded(rhs.Size(), padded);
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const std::vector<T>& rhs) noexcept : Vector(rhs.size())
	{
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(const std::vector<T>& rhs, const PaddedExtent paddedExtent) noexcept : Vector(rhs.size(), paddedExtent)
	{
		this->CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::Vector(std::initializer_list<T> init) noexcept : Vector(std::vector<T>(init))
	{
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>& Vector<T, ProviderT, SizeT, PaddedSizeT>::operator=(const Vector& rhs) noexcept
	{
		if (this == &rhs)
			return *this;
		if (this->Size() != rhs.Size())
		{
			if constexpr (SizeT == Dynamic)
			{
				Deallocate();
				const std::size_t padded = (PaddedSizeT != Dynamic) ? PaddedSizeT : rhs.Size();
				AllocatePadded(rhs.Size(), padded);
			}
			else
				assert(false && "Cannot resize static Vector");
		}
		this->CopyFrom(rhs);
		return *this;
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>& Vector<T, ProviderT, SizeT, PaddedSizeT>::operator=(Vector&& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		Deallocate();

		_size = rhs._size;
		_paddedSize = rhs._paddedSize;
		_storage = rhs._storage;
		if constexpr (!UseStaticStorage)
			rhs._storage.ptr = nullptr;
		if constexpr (SizeT == Dynamic)
			rhs._size.Set(0);
		if constexpr (PaddedSizeT == Dynamic)
			rhs._paddedSize.Set(0);
		return *this;
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	template<VectorExpression OtherVecT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>& Vector<T, ProviderT, SizeT, PaddedSizeT>::operator=(const OtherVecT& rhs) noexcept
	{
		if (this->Size() != rhs.Size())
		{
			if constexpr (SizeT == Dynamic)
			{
				Deallocate();
				const std::size_t padded = (PaddedSizeT != Dynamic) ? PaddedSizeT : rhs.Size();
				AllocatePadded(rhs.Size(), padded);
			}
			else
				assert(false && "Cannot resize static Vector");
		}
		this->CopyFrom(rhs);
		return *this;
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	Vector<T, ProviderT, SizeT, PaddedSizeT>::~Vector() noexcept
	{
		Deallocate();
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	std::ostream& operator<<(std::ostream& os, const VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>& vec) noexcept
	{
		const auto v = vec.Get();
		for (std::size_t i = 0; i < v.size(); ++i)
			os << v[i] << ",";
		return os;
	}

	template<typename T, Provider ProviderT>
	constexpr Vector<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t size) noexcept
	{
		Vector<T, ProviderT> v(size);
		v.LinSpace(x0, x1);
		return v;
	}

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
		requires (SizeT != Dynamic)
	constexpr Vector<T, ProviderT, SizeT, PaddedSizeT> LinSpace(const T x0, const T x1) noexcept
	{
		Vector<T, ProviderT, SizeT, PaddedSizeT> v;
		v.LinSpace(x0, x1);
		return v;
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> RandomUniform(const std::size_t size, const unsigned seed) noexcept
	{
		Vector<T, ProviderT> v(size);
		v.RandomUniform(seed);
		return v;
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> RandomGaussian(const std::size_t size, const unsigned seed) noexcept
	{
		Vector<T, ProviderT> v(size);
		v.RandomGaussian(seed);
		return v;
	}

	template<VectorExpression Vec1T, VectorExpression Vec2T>
	void RandomShufflePair(Vec1T& v1, Vec2T& v2, const unsigned seed) noexcept
	{
		v1.RandomShufflePair(v2, seed);
	}

	template<typename T, Provider ProviderT>
	void RandomShufflePair(Vector<T, ProviderT>& v1, Vector<T, ProviderT>& v2, const unsigned seed) noexcept
	{
		v1.RandomShufflePair(v2, seed);
	}

	template<VectorExpression VecT>
	auto ZerosLike(const VecT& vec) noexcept
	{
		using V = std::remove_cvref_t<VecT>;
		return Vector<typename V::ScalarType, V::ProviderValue, V::StaticSize>(vec.Size(), typename V::ScalarType(0));
	}

	template<VectorExpression VecT>
	auto OnesLike(const VecT& vec) noexcept
	{
		using V = std::remove_cvref_t<VecT>;
		return Vector<typename V::ScalarType, V::ProviderValue, V::StaticSize>(vec.Size(), typename V::ScalarType(1));
	}
}	 // namespace la

#pragma once

#include "Dense/Padding.h"
#include "Dense/Storage.h"
#include "VectorBase.h"
#include "VectorView.h"

#include "Npy++.h"
#include <filesystem>
#include <initializer_list>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT>
	class TridiagonalMatrix;

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT>
	class Vector: public VectorBase<Vector<T, ProviderT, SizeT, PaddedSizeT>, T, ProviderT, SizeT, 1>
	{
		static_assert(!std::is_const_v<T>, "Owning la::Vector<T, ...> must use a non-const T; use la::VectorView<const T, ...> for read-only views");
		static_assert(detail::IsValidStaticPadding(SizeT, PaddedSizeT), "PaddedSizeT must be >= SizeT");

	public:
		using VectorBaseType = VectorBase<Vector<T, ProviderT, SizeT, PaddedSizeT>, T, ProviderT, SizeT, 1>;
		using ScalarType = typename VectorBaseType::ScalarType;
		static constexpr MathDomain Domain = VectorBaseType::Domain;
		static constexpr bool IsView = false;
		static constexpr std::size_t StaticPaddedSize = PaddedSizeT;
		static constexpr bool UseStaticStorage = OnHost<ProviderT>() && (SizeT != Dynamic);

	private:
		friend VectorBaseType;
		friend class TridiagonalMatrix<T, ProviderT>;

		static consteval std::size_t DefaultStaticPaddedSize() noexcept
		{
			if constexpr (PaddedSizeT != Dynamic)
				return PaddedSizeT;
			else if constexpr (SizeT == Dynamic || SizeT == 0)
				return 0;
			else
				return Padded<true, T, ProviderT>(SizeT);
		}

		static constexpr std::size_t StaticCapacity = UseStaticStorage ? DefaultStaticPaddedSize() : std::size_t { 0 };
		using StorageType = std::conditional_t<UseStaticStorage, detail::StaticStorage<T, StaticCapacity>, detail::DynamicStorage<T, ProviderT>>;

		void AllocatePadded(const std::size_t logicalSize, const std::size_t paddedSize) noexcept;
		void Deallocate() noexcept;

	public:
		Vector() noexcept;
		explicit Vector(const std::size_t size) noexcept;
		explicit Vector(const std::size_t size, const T value) noexcept;
		explicit Vector(const PaddedExtent paddedExtent) noexcept
			requires (SizeT != Dynamic);
		Vector(const std::size_t size, const PaddedExtent paddedExtent) noexcept;
		Vector(const std::size_t size, const T value, const PaddedExtent paddedExtent) noexcept;

		Vector(const Vector& rhs) noexcept;
		Vector(Vector&& rhs) noexcept;
		template<VectorExpression OtherVecT>
		explicit Vector(const OtherVecT& rhs) noexcept;
		explicit Vector(const std::vector<T>& rhs) noexcept;
		Vector(const std::vector<T>& rhs, const PaddedExtent paddedExtent) noexcept;
		Vector(std::initializer_list<T> init) noexcept;

		Vector& operator=(const Vector& rhs) noexcept;
		Vector& operator=(Vector&& rhs) noexcept;
		template<VectorExpression OtherVecT>
		Vector& operator=(const OtherVecT& rhs) noexcept;

		~Vector() noexcept;

	private:
		[[nodiscard]] constexpr const T* DataImpl() const noexcept { return _storage.Data(); }
		[[nodiscard]] constexpr T* DataImpl() noexcept { return _storage.Data(); }
		[[nodiscard]] constexpr std::size_t SizeImpl() const noexcept { return _size.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedSizeImpl() const noexcept { return _paddedSize.Get(); }
		[[nodiscard]] constexpr std::size_t StrideImpl() const noexcept { return 1; }

		[[no_unique_address]] detail::ExtentStorage<SizeT> _size {};
		[[no_unique_address]] detail::ExtentStorage<PaddedSizeT> _paddedSize {};
		StorageType _storage {};
	};

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	[[nodiscard]] Vector<std::remove_const_t<T>, ProviderT, SizeT> operator*(const T alpha, const VectorBase<VectorView<T, ProviderT, SizeT, StrideT>, T, ProviderT, SizeT, StrideT>& vec) noexcept
	{
		return vec * alpha;
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	[[nodiscard]] Vector<std::remove_const_t<T>, ProviderT, SizeT> operator*(const std::remove_const_t<T> alpha, const VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>& vec) noexcept
	{
		return vec * alpha;
	}

	template<typename DerivedT, typename T, Provider ProviderT, std::size_t SizeT, std::size_t StrideT>
	std::ostream& operator<<(std::ostream& os, const VectorBase<DerivedT, T, ProviderT, SizeT, StrideT>& vec) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Vector<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t size) noexcept;

	template<typename T, Provider ProviderT, std::size_t SizeT, std::size_t PaddedSizeT = Dynamic>
		requires (SizeT != Dynamic)
	[[nodiscard]] constexpr Vector<T, ProviderT, SizeT, PaddedSizeT> LinSpace(const T x0, const T x1) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> RandomUniform(const std::size_t size, const unsigned seed = 1234) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> RandomGaussian(const std::size_t size, const unsigned seed = 1234) noexcept;

	template<VectorExpression Vec1T, VectorExpression Vec2T>
	void RandomShufflePair(Vec1T& v1, Vec2T& v2, const unsigned seed = 1234) noexcept;

	template<typename T, Provider ProviderT>
	void RandomShufflePair(Vector<T, ProviderT>& v1, Vector<T, ProviderT>& v2, const unsigned seed = 1234) noexcept;

	template<VectorExpression VecT>
	[[nodiscard]] auto ZerosLike(const VecT& vec) noexcept;

	template<VectorExpression VecT>
	[[nodiscard]] auto OnesLike(const VecT& vec) noexcept;
}	 // namespace la

#include "Dense/Vector/VectorBase.tpp"
#include "Dense/Vector/Vector.tpp"

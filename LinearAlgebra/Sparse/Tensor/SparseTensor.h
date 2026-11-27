#pragma once

#include "Sparse/Tensor/SparseTensorView.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT>
	class SparseTensor: public SparseTensorBase<SparseTensor<T, ProviderT>, T, ProviderT>
	{
		static_assert(!std::is_const_v<T>, "Owning la::SparseTensor<T, ...> must use a non-const T; use la::SparseTensorView<const T, ...> for read-only views");

	public:
		using SparseTensorBaseType = SparseTensorBase<SparseTensor<T, ProviderT>, T, ProviderT>;
		using ScalarType = typename SparseTensorBaseType::ScalarType;
		static constexpr MathDomain Domain = SparseTensorBaseType::Domain;
		static constexpr bool IsView = false;

		using SparseKeyValueTriple = la::SparseKeyValueTriple<T>;

		// constructors
		constexpr SparseTensor() noexcept = default;
		SparseTensor(const std::vector<std::vector<SparseKeyValueTriple>>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept;
		explicit SparseTensor(const SparseTensorView<const T, ProviderT>& rhs) noexcept;
		SparseTensor(const SparseTensor& rhs) noexcept;
		SparseTensor(SparseTensor&& rhs) noexcept;
		SparseTensor& operator=(const SparseTensor& rhs) noexcept;
		SparseTensor& operator=(SparseTensor&& rhs) noexcept;
		~SparseTensor() noexcept;

		void FromBinaryFile(const std::filesystem::path& file) noexcept;

	private:
		friend SparseTensorBaseType;

		void Release() noexcept;
		void AllocateAndCopyFrom(const SparseTensorView<const T, ProviderT>& rhs) noexcept;
		void AllocateHandleIfSupported() noexcept;
		void FreeHandleIfAllocated() noexcept;

		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows; }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols; }
		[[nodiscard]] constexpr std::size_t SlicesImpl() const noexcept { return _nCubes; }
		[[nodiscard]] constexpr std::size_t NonZeroesImpl() const noexcept { return _nnz; }
		[[nodiscard]] constexpr const T* ValuesDataImpl() const noexcept { return _values; }
		[[nodiscard]] constexpr T* ValuesDataImpl() noexcept { return _values; }
		[[nodiscard]] constexpr const int* InnerIndicesDataImpl() const noexcept { return _innerIndices; }
		[[nodiscard]] constexpr const int* OuterPointersDataImpl() const noexcept { return _outerPointers; }
		[[nodiscard]] constexpr std::uintptr_t ThirdPartyHandleImpl() const noexcept { return _thirdPartyHandle; }

		std::size_t _nRows = 0;
		std::size_t _nCols = 0;
		std::size_t _nCubes = 0;
		std::size_t _nnz = 0;
		T* _values = nullptr;
		int* _innerIndices = nullptr;
		int* _outerPointers = nullptr;
		std::uintptr_t _thirdPartyHandle = 0x0;
	};

	template<typename OStream, SparseTensorExpression TensorT>
	OStream& operator<<(OStream& os, const TensorT& c);

	template<typename T, Provider ProviderT>
	using SparseCube = SparseTensor<T, ProviderT>;

	template<typename T, Provider ProviderT>
	using SparseCubeView = SparseTensorView<T, ProviderT>;
}	 // namespace la

#include "Sparse/Tensor/SparseTensorBase.tpp"
#include "Sparse/Tensor/SparseTensor.tpp"

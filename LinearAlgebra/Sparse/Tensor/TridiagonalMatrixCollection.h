
#pragma once

#include "Dense/Matrix/Matrix.h"
#include "../Matrix/TridiagonalMatrix.h"
#include "Npy++.h"

#include <filesystem>

namespace la
{
	namespace detail
	{
		template<typename T, MemoryDomain DomainT>
		class TridiagonalMatrixCollection
		{
			static constexpr auto Domain = DomainTypeTraits<T>::Domain;

		public:
			using ScalarType = std::remove_const_t<T>;
			static constexpr MemoryDomain DomainValue = DomainT;

			// constructors
			TridiagonalMatrixCollection() = default;

			// you need to populate each matrix individually after creation
			TridiagonalMatrixCollection(const std::size_t nRows, const std::size_t nMatrices) noexcept;
			TridiagonalMatrixCollection(const TridiagonalMatrixCollection& rhs) noexcept;
			TridiagonalMatrixCollection(TridiagonalMatrixCollection&& rhs) noexcept;
			TridiagonalMatrixCollection& operator=(const TridiagonalMatrixCollection& rhs) noexcept;
			TridiagonalMatrixCollection& operator=(TridiagonalMatrixCollection&& rhs) noexcept;

			const TridiagonalMatrix<T, DomainT>& GetMatrix(const std::size_t k) const noexcept { return _matrices[k]; }
			void SetMatrix(const TridiagonalMatrix<T, DomainT>& m, const std::size_t k) noexcept;

			// Utilities
			[[nodiscard]] constexpr auto Rows() const noexcept { return _diagonals.Rows(); }
			[[nodiscard]] constexpr auto Cols() const noexcept { return _diagonals.Cols(); }
			[[nodiscard]] constexpr auto Matrices() const noexcept { return _matrices.size(); }
			[[nodiscard]] constexpr auto Size() const noexcept { return Rows() * Cols() * Matrices(); }
			[[nodiscard]] constexpr auto NonZeroes() const noexcept { return 3 * _diagonals.Rows() * Matrices(); }

			[[nodiscard]] const Matrix<T, DomainT>& GetLowerDiagonals() const noexcept;
			[[nodiscard]] const Matrix<T, DomainT>& GetDiagonals() const noexcept;
			[[nodiscard]] const Matrix<T, DomainT>& GetUpperDiagonals() const noexcept;

			// Serialization (.npz archive with "shape", "lower", "diagonal", "upper")
			void ToBinaryFile(const std::filesystem::path& file) const noexcept;
			void FromBinaryFile(const std::filesystem::path& file) noexcept;

			template<typename OStream>
			friend OStream& operator<<(OStream& os, const TridiagonalMatrixCollection& c)
			{
				for (std::size_t k = 0; k < c.Matrices(); ++k)
					os << c.GetMatrix(k) << "\n";
				return os;
			}

		protected:
			void SetUp(const std::size_t nMatrices) noexcept;

		protected:
			Matrix<T, DomainT> _lowerDiagonals {};
			Matrix<T, DomainT> _diagonals {};
			Matrix<T, DomainT> _upperDiagonals {};

		private:
			std::vector<TridiagonalMatrix<T, DomainT>> _matrices {};
		};
	}	 // namespace detail

	template<typename T, MemoryDomain DomainT>
	using StridedTridiagonalMatrices = detail::TridiagonalMatrixCollection<T, DomainT>;

	template<typename T, MemoryDomain DomainT>
	class InterleavedTridiagonalMatrices: public detail::TridiagonalMatrixCollection<T, DomainT>
	{
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		// constructors
		InterleavedTridiagonalMatrices() = default;

		InterleavedTridiagonalMatrices(const InterleavedTridiagonalMatrices& rhs) noexcept = default;
		InterleavedTridiagonalMatrices(InterleavedTridiagonalMatrices&& rhs) noexcept = default;
		InterleavedTridiagonalMatrices& operator=(const InterleavedTridiagonalMatrices& rhs) noexcept = default;
		InterleavedTridiagonalMatrices& operator=(InterleavedTridiagonalMatrices&& rhs) noexcept = default;

		InterleavedTridiagonalMatrices(const StridedTridiagonalMatrices<T, DomainT>& rhs) noexcept;
		InterleavedTridiagonalMatrices(StridedTridiagonalMatrices<T, DomainT>&& rhs) noexcept;
		InterleavedTridiagonalMatrices& operator=(const StridedTridiagonalMatrices<T, DomainT>& rhs) noexcept;
		InterleavedTridiagonalMatrices& operator=(StridedTridiagonalMatrices<T, DomainT>&& rhs) noexcept;

	private:
		void Transpose() noexcept;
	};

}	 // namespace la

#include "TridiagonalMatrixCollection.tpp"

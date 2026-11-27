#pragma once

#include "Utilities/Assert.h"

#include <array>
#include <cstddef>
#include <cstring>
#include <type_traits>

#ifdef LA_USE_MKL
	#include <mkl.h>
#endif

namespace la::routines::host::mkl
{
	template<typename T>
	class PardisoContext final
	{
		static constexpr std::size_t bufferDimension = 64;
		static constexpr int matrixType = 11;	 // real and non-symmetric

	public:
		PardisoContext() noexcept { SetUp(); }
		PardisoContext(const PardisoContext&) = delete;
		PardisoContext(PardisoContext&& rhs) noexcept : _parameters(rhs._parameters)
		{
			std::memcpy(_handle, rhs._handle, sizeof(_handle));
			std::memset(rhs._handle, 0, sizeof(rhs._handle));
			rhs._parameters.fill(0);
		}
		PardisoContext& operator=(const PardisoContext&) = delete;
		PardisoContext& operator=(PardisoContext&& rhs) noexcept
		{
			if (this != &rhs)
			{
				std::memcpy(_handle, rhs._handle, sizeof(_handle));
				_parameters = rhs._parameters;
				std::memset(rhs._handle, 0, sizeof(rhs._handle));
				rhs._parameters.fill(0);
			}
			return *this;
		}
		~PardisoContext() noexcept = default;

		[[nodiscard]] bool IsConfigured() const noexcept { return _parameters[0] != 0; }

		[[nodiscard]] bool Factor(const T* const values, const int* const colIndices, const int* const rowPtr, const std::size_t nRows, int* const permutation) noexcept
		{
#ifdef LA_USE_MKL
			static constexpr int maxfct = 1;
			static constexpr int mnum = 1;
			static constexpr int phase = 12;
			static constexpr int msglvl = 0;
			static constexpr int nRhs = 0;
			const int n = static_cast<int>(nRows);
			int err = 0;
			pardiso(_handle, &maxfct, &mnum, &matrixType, &phase, &n, const_cast<T*>(values), const_cast<int*>(rowPtr), const_cast<int*>(colIndices), permutation, &nRhs,
					_parameters.data(), &msglvl, nullptr, nullptr, &err);
			return err == 0;
#else
			assert(false);
			return false;
#endif
		}

		[[nodiscard]] bool Solve(const T* const values, const int* const colIndices, const int* const rowPtr, const std::size_t nRows, const T* const rhs,
								 const std::size_t nColsRhs, T* const solution, int* const permutation) noexcept
		{
#ifdef LA_USE_MKL
			static constexpr int maxfct = 1;
			static constexpr int mnum = 1;
			static constexpr int phase = 33;
			static constexpr int msglvl = 0;
			const int n = static_cast<int>(nRows);
			const int nRhs = static_cast<int>(nColsRhs);
			int err = 0;
			pardiso(_handle, &maxfct, &mnum, &matrixType, &phase, &n, const_cast<T*>(values), const_cast<int*>(rowPtr), const_cast<int*>(colIndices), permutation, &nRhs,
					_parameters.data(), &msglvl, const_cast<T*>(rhs), solution, &err);
			return err == 0;
#else
			assert(false);
			return false;
#endif
		}

		void TearDown(int* const permutation, const std::size_t nRows) noexcept
		{
#ifdef LA_USE_MKL
			static constexpr int maxfct = 1;
			static constexpr int mnum = 1;
			static constexpr int phase = -1;
			static constexpr int msglvl = 0;
			const int n = static_cast<int>(nRows);
			int err = 0;
			pardiso(_handle, &maxfct, &mnum, &matrixType, &phase, &n, nullptr, nullptr, nullptr, permutation, nullptr, _parameters.data(), &msglvl, nullptr, nullptr, &err);
			LA_ASSUME(err == 0);
#else
			assert(false);
#endif
		}

	private:
		void SetUp() noexcept
		{
			std::memset(_handle, 0, sizeof(_handle));
			_parameters.fill(0);

			// Intel oneAPI MKL PARDISO iparm parameters (0-based indexing)
			_parameters[0] = 1;	   // Do not use the default configuration
			_parameters[1] = 0;	   // Fill-in reducing ordering: minimum degree
			if constexpr (std::is_same_v<T, float>)
			{
				_parameters[7] = -5;	// Up to 5 iterative refinement steps with extended-precision residuals
				_parameters[9] = 3;		// Perturb the pivot elements with 1e-3
			}
			else if constexpr (std::is_same_v<T, double>)
			{
				_parameters[7] = 2;		// Up to 2 iterative refinement steps
				_parameters[9] = 13;	// Perturb the pivot elements with 1e-13
			}
			else
				StaticAssertFail<T>();
			_parameters[10] = 1;	// Enable scaling for non-symmetric matrices
			_parameters[12] = 1;	// Enable matching for non-symmetric matrices
			_parameters[17] = 1;	// Disable reporting nnz in factors
			_parameters[18] = 1;	// Disable reporting Mflops
			if constexpr (std::is_same_v<T, float>)
				_parameters[27] = 1;	// Single precision
			else if constexpr (std::is_same_v<T, double>)
				_parameters[27] = 0;	// Double precision
			else
				StaticAssertFail<T>();
			_parameters[34] = 1;	// C-style (0-based) indexing
		}

		void* _handle[bufferDimension] {};
		std::array<int, bufferDimension> _parameters {};
	};
}	 // namespace la::routines::host::mkl

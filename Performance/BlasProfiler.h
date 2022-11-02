
#pragma once

#include "Matrix.h"
#include "Profiler/Profiler.h"
#include "Vector.h"

#include "Solvers/LuDenseSolver.h"
#include "Solvers/QrDenseSolver.h"

#include "Kernels/DeviceManager.h"

namespace la::perf
{
	struct Config: public ::perf::Config
	{
		std::size_t N = 0;
	};

	template<typename T, la::Provider ProviderT>
	class MatrixVectorDot final: public ::perf::Profiler<MatrixVectorDot<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<MatrixVectorDot<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<MatrixVectorDot<T, ProviderT>, Config>::Profiler;

	private:
		using Matrix = la::Matrix<T, ProviderT>;
		using Vector = la::Vector<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating matrix... ";
			A = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating vector... ";
			u = la::RandomGaussian<T, ProviderT>(this->_config.N);

			std::cout << "creating result... ";
			result = Vector(this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.Dot(result, u);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		Matrix A {};
		Vector u {};
		Vector result {};
	};

	template<typename T, la::Provider ProviderT>
	class MatrixMultiply final: public ::perf::Profiler<MatrixMultiply<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<MatrixMultiply<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<MatrixMultiply<T, ProviderT>, Config>::Profiler;

	private:
		using Matrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating matrix 1... ";
			A = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating matrix 2... ";
			B = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = Matrix(this->_config.N, this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.Multiply(result, B);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		Matrix A {};
		Matrix B {};
		Matrix result {};
	};

	template<typename T, la::Provider ProviderT>
	class MatrixTransposeMultiply final: public ::perf::Profiler<MatrixTransposeMultiply<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<MatrixTransposeMultiply<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<MatrixTransposeMultiply<T, ProviderT>, Config>::Profiler;

	private:
		using Matrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating matrix 1... ";
			A = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating matrix 2... ";
			B = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = Matrix(this->_config.N, this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.Multiply(result, B, la::MatrixOperation::Transpose);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		Matrix A {};
		Matrix B {};
		Matrix result {};
	};

	template<typename T, la::Provider ProviderT, typename SolverT>
	class DenseSolver final: public ::perf::Profiler<DenseSolver<T, ProviderT, SolverT>, Config>
	{
		using Base = ::perf::Profiler<DenseSolver<T, ProviderT, SolverT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<DenseSolver<T, ProviderT, SolverT>, Config>::Profiler;

	private:
		using Matrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating matrix 1... ";
			A = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);
			auto _A = A.Get();
			for (std::size_t i = 0; i < A.Rows(); ++i)
				_A[i + i * A.Rows()] += T(10);
			A = Matrix(_A, this->_config.N, this->_config.N);

			std::cout << "creating matrix 2... ";
			rhs = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating matrix 2 copy... ";
			rhsCopy = rhs;

			std::cout << "setup solver... ";
			solver.Precompute(A);
			std::cout << "done!" << std::endl;
		}

		inline void PreRunImpl() noexcept {}
		inline void RunImpl() noexcept
		{
			solver.SolveInPlace(rhs);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PostRunImpl() noexcept { rhs = rhsCopy; }

		inline void OnEndImpl() noexcept {}

	private:
		Matrix A {};
		Matrix rhs {};
		Matrix rhsCopy {};

		SolverT solver {};
	};
}	 // namespace la::perf


#pragma once

#include "Routines/Device/DeviceManager.h"
#include "../../LinearAlgebra/LinearAlgebra.h"
#include "Profiler.h"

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
			solver.Factor(A);
			std::cout << "done!" << std::endl;
		}

		inline void PreRunImpl() noexcept {}
		inline void RunImpl() noexcept
		{
			if (!solver.Solve(rhs))
				std::abort();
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

	template<typename T, la::Provider ProviderT>
	class SparseMatrixVectorDot final: public ::perf::Profiler<SparseMatrixVectorDot<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<SparseMatrixVectorDot<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<SparseMatrixVectorDot<T, ProviderT>, Config>::Profiler;

	private:
		using Matrix = la::SparseMatrix<T, ProviderT>;
		using Vector = la::Vector<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating sparse matrix... ";
			std::vector<typename la::SparseMatrix<T, ProviderT>::SparseKeyValueTriple> triples;
			triples.emplace_back(0, 0, -1.0f);
			triples.emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < this->_config.N - 1; ++i)
			{
				triples.emplace_back(i, i - 1, 1.1f * static_cast<float>(i));
				triples.emplace_back(i, i, 1.0f * static_cast<float>(i));
				triples.emplace_back(i, i + 1, 1.2f * static_cast<float>(i));
			}
			triples.emplace_back(this->_config.N - 1, this->_config.N - 2, -3.0f);
			triples.emplace_back(this->_config.N - 1, this->_config.N - 1, -4.0f);
			A = la::SparseMatrix<T, ProviderT>(triples, this->_config.N, this->_config.N);

			std::cout << "creating vector... ";
			u = la::RandomGaussian<T, ProviderT>(this->_config.N);

			std::cout << "creating result... ";
			result = Vector(this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.Dot(result, u, workBuffer);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		Matrix A {};
		Vector u {};
		Vector workBuffer {};
		Vector result {};
	};

	template<typename T, la::Provider ProviderT>
	class SparseMatrixMultiply final: public ::perf::Profiler<SparseMatrixMultiply<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<SparseMatrixMultiply<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<SparseMatrixMultiply<T, ProviderT>, Config>::Profiler;

	private:
		using DenseMatrix = la::Matrix<T, ProviderT>;
		using SparseMatrix = la::SparseMatrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating sparse matrix... ";
			std::vector<typename SparseMatrix::SparseKeyValueTriple> triples;
			triples.emplace_back(0, 0, -1.0f);
			triples.emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < this->_config.N - 1; ++i)
			{
				triples.emplace_back(i, i - 1, 1.1f * static_cast<float>(i));
				triples.emplace_back(i, i, 1.0f * static_cast<float>(i));
				triples.emplace_back(i, i + 1, 1.2f * static_cast<float>(i));
			}
			triples.emplace_back(this->_config.N - 1, this->_config.N - 2, -3.0f);
			triples.emplace_back(this->_config.N - 1, this->_config.N - 1, -4.0f);
			A = SparseMatrix(triples, this->_config.N, this->_config.N);

			std::cout << "creating dense matrix... ";
			B = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = DenseMatrix(this->_config.N, this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.Multiply(result, B, workBuffer);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		SparseMatrix A {};
		DenseMatrix B {};
		DenseMatrix result {};
		Vector<T, ProviderT> workBuffer {};
	};

	template<typename T, la::Provider ProviderT>
	class TridiagonalMatrixVectorDot final: public ::perf::Profiler<TridiagonalMatrixVectorDot<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<TridiagonalMatrixVectorDot<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<TridiagonalMatrixVectorDot<T, ProviderT>, Config>::Profiler;

	private:
		using Matrix = la::TridiagonalMatrix<T, ProviderT>;
		using Vector = la::Vector<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating sparse matrix... ";
			std::vector<typename la::TridiagonalMatrix<T, ProviderT>::Row> rows;
			rows.emplace_back(0.0f, -1.0f, -2.0f);
			for (std::size_t i = 1; i < this->_config.N - 1; ++i)
				rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
			rows.emplace_back(-3.0f, -4.0f, 0.0f);
			A = la::TridiagonalMatrix<T, ProviderT>(rows);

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
	class TridiagonalMatrixMultiply final: public ::perf::Profiler<TridiagonalMatrixMultiply<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<TridiagonalMatrixMultiply<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<TridiagonalMatrixMultiply<T, ProviderT>, Config>::Profiler;

	private:
		using TridiagonalMatrix = la::TridiagonalMatrix<T, ProviderT>;
		using Matrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating sparse matrix... ";
			std::vector<typename la::TridiagonalMatrix<T, ProviderT>::Row> rows;
			rows.emplace_back(0.0f, -1.0f, -2.0f);
			for (std::size_t i = 1; i < this->_config.N - 1; ++i)
				rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
			rows.emplace_back(-3.0f, -4.0f, 0.0f);
			A = la::TridiagonalMatrix<T, ProviderT>(rows);

			std::cout << "creating vector... ";
			u = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = Matrix(this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.Multiply(result, u);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		TridiagonalMatrix A {};
		Matrix u {};
		Matrix result {};
	};

	template<typename T, la::Provider ProviderT, typename SolverT>
	class SparseSolver final: public ::perf::Profiler<SparseSolver<T, ProviderT, SolverT>, Config>
	{
		using Base = ::perf::Profiler<SparseSolver<T, ProviderT, SolverT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<SparseSolver<T, ProviderT, SolverT>, Config>::Profiler;

	private:
		using SparseMatrix = la::SparseMatrix<T, ProviderT>;
		using DenseMatrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating sparse matrix... ";
			std::vector<typename SparseMatrix::SparseKeyValueTriple> triples;
			triples.emplace_back(0, 0, -1.0f);
			triples.emplace_back(0, 1, -2.0f);
			for (std::size_t i = 1; i < this->_config.N - 1; ++i)
			{
				triples.emplace_back(i, i - 1, 1.1f * static_cast<float>(i));
				triples.emplace_back(i, i, 1.0f * static_cast<float>(i));
				triples.emplace_back(i, i + 1, 1.2f * static_cast<float>(i));
			}
			triples.emplace_back(this->_config.N - 1, this->_config.N - 2, -3.0f);
			triples.emplace_back(this->_config.N - 1, this->_config.N - 1, -4.0f);
			A = SparseMatrix(triples, this->_config.N, this->_config.N);

			std::cout << "creating rhs... ";
			rhs = la::LinSpace<T, ProviderT>(1.0, 2.0, this->_config.N, this->_config.N);

			result = DenseMatrix(this->_config.N, this->_config.N);

			std::cout << "setup solver... ";
			solver.Precompute(A);
			std::cout << "done!" << std::endl;
		}

		inline void PreRunImpl() noexcept {}
		inline void RunImpl() noexcept
		{
			if (!solver.Solve(result, rhs))
				std::abort();
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		SparseMatrix A {};
		DenseMatrix rhs {};
		DenseMatrix result {};

		SolverT solver {};
	};

	template<typename T, la::Provider ProviderT, typename SolverT>
	class TridiagonalSolver final: public ::perf::Profiler<TridiagonalSolver<T, ProviderT, SolverT>, Config>
	{
		using Base = ::perf::Profiler<TridiagonalSolver<T, ProviderT, SolverT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<TridiagonalSolver<T, ProviderT, SolverT>, Config>::Profiler;

	private:
		using TridiagonalMatrix = la::TridiagonalMatrix<T, ProviderT>;
		using DenseMatrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating sparse matrix... ";
			std::vector<typename TridiagonalMatrix::Row> rows;
			rows.emplace_back(0.0f, -1.0f, -2.0f);
			for (std::size_t i = 1; i < this->_config.N - 1; ++i)
				rows.emplace_back(1.1f * static_cast<float>(i), 1.0f * static_cast<float>(i), 1.2f * static_cast<float>(i));
			rows.emplace_back(-3.0f, -4.0f, 0.0f);
			A = TridiagonalMatrix(rows);

			std::cout << "creating rhs... ";
			rhs = la::LinSpace<T, ProviderT>(1.0, 2.0, this->_config.N, this->_config.N);

			result = DenseMatrix(this->_config.N, this->_config.N);

			std::cout << "setup solver... ";
			solver.Factor(A);
			std::cout << "done!" << std::endl;
		}

		inline void PreRunImpl() noexcept {}
		inline void RunImpl() noexcept
		{
			if (!solver.Solve(result, rhs))
				std::abort();
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		TridiagonalMatrix A {};
		DenseMatrix rhs {};
		DenseMatrix result {};

		SolverT solver {};
	};

#ifdef LA_USE_CUDA
	template<typename T, la::Provider ProviderT>
	class BatchedTridiagonalSolver final: public ::perf::Profiler<BatchedTridiagonalSolver<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<BatchedTridiagonalSolver<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<BatchedTridiagonalSolver<T, ProviderT>, Config>::Profiler;

	private:
		using TridiagonalMatrix = la::StridedTridiagonalMatrices<T, ProviderT>;
		using DenseMatrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating sparse matrix... ";
			A = TridiagonalMatrix(this->_config.N, this->_config.N);
			for (std::size_t n = 0; n < this->_config.N; ++n)
			{
				std::vector<typename la::TridiagonalMatrix<T, ProviderT>::Row> rows;
				rows.emplace_back(0.0, -3.0 * static_cast<double>(n + 1), -2.0 * static_cast<double>(n + 1));
				for (std::size_t i = 1; i < this->_config.N - 1; ++i)
					rows.emplace_back(1.1 * static_cast<double>(i), 1.0 * static_cast<double>(i), 1.2 * static_cast<double>(i));
				rows.emplace_back(-3.0, -4.0, 0.0);
				A.SetMatrix(la::TridiagonalMatrix<T, ProviderT>(rows), n);
			}

			std::cout << "creating rhs... ";
			rhs = la::LinSpace<T, ProviderT>(1.0, 2.0, this->_config.N, this->_config.N);

			result = DenseMatrix(this->_config.N, this->_config.N);

			std::cout << "setup solver... ";
			solver.Precompute(A);
			std::cout << "done!" << std::endl;
		}

		inline void PreRunImpl() noexcept {}
		inline void RunImpl() noexcept
		{
			if (!solver.Solve(result, rhs))
				std::abort();
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		TridiagonalMatrix A {};
		DenseMatrix rhs {};
		DenseMatrix result {};

		::la::BatchedTridiagonalSolver<T, ProviderT> solver {};
	};
#endif

	template<typename T, la::Provider ProviderT>
	class CubeVectorDot final: public ::perf::Profiler<CubeVectorDot<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<CubeVectorDot<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<CubeVectorDot<T, ProviderT>, Config>::Profiler;

	private:
		using Cube = la::Cube<T, ProviderT>;
		using Matrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating matrix... ";
			A = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N, this->_config.N);

			std::cout << "creating vector... ";
			u = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = Matrix(this->_config.N, this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.BatchedDot(result, u);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		Cube A {};
		Matrix u {};
		Matrix result {};
	};

	template<typename T, la::Provider ProviderT>
	class CubeMultiply final: public ::perf::Profiler<CubeMultiply<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<CubeMultiply<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<CubeMultiply<T, ProviderT>, Config>::Profiler;

	private:
		using Cube = la::Cube<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::cout << "creating matrix... ";
			A = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N, this->_config.N);

			std::cout << "creating vector... ";
			u = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = Cube(this->_config.N, this->_config.N, this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.BatchedMultiply(result, u);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		Cube A {};
		Cube u {};
		Cube result {};
	};

	template<typename T, la::Provider ProviderT>
	class SparseCubeVectorDot final: public ::perf::Profiler<SparseCubeVectorDot<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<SparseCubeVectorDot<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<SparseCubeVectorDot<T, ProviderT>, Config>::Profiler;

	private:
		using SparseCube = la::SparseCube<T, ProviderT>;
		using Matrix = la::Matrix<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::vector<std::vector<typename la::SparseMatrix<T, ProviderT>::SparseKeyValueTriple>> triples(this->_config.N);
			for (std::size_t m = 0; m < this->_config.N; ++m)
			{
				triples[m].emplace_back(0, 0, -1.0f);
				triples[m].emplace_back(0, 1, -2.0f);
				for (std::size_t i = 1; i < this->_config.N - 1; ++i)
				{
					triples[m].emplace_back(i, i - 1, T(1.1) * static_cast<T>(i));
					triples[m].emplace_back(i, i, T(1.0) * static_cast<T>(i));
					triples[m].emplace_back(i, i + 1, T(1.2) * static_cast<T>(i));
				}
				triples[m].emplace_back(this->_config.N - 1, this->_config.N - 2, T(-3.0));
				triples[m].emplace_back(this->_config.N - 1, this->_config.N - 1, T(-4.0));
			}
			A = SparseCube(triples, this->_config.N, this->_config.N);

			std::cout << "creating vector... ";
			u = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = Matrix(this->_config.N, this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.BatchedDot(result, u);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		SparseCube A {};
		Matrix u {};
		Matrix result {};
	};

	template<typename T, la::Provider ProviderT>
	class SparseCubeMultiply final: public ::perf::Profiler<SparseCubeMultiply<T, ProviderT>, Config>
	{
		using Base = ::perf::Profiler<SparseCubeMultiply<T, ProviderT>, Config>;
		friend Base;

	public:
		using ::perf::Profiler<SparseCubeMultiply<T, ProviderT>, Config>::Profiler;

	private:
		using SparseCube = la::SparseCube<T, ProviderT>;
		using Cube = la::Cube<T, ProviderT>;

		inline void OnStartImpl() noexcept
		{
			std::vector<std::vector<typename la::SparseMatrix<T, ProviderT>::SparseKeyValueTriple>> triples(this->_config.N);
			for (std::size_t m = 0; m < this->_config.N; ++m)
			{
				triples[m].emplace_back(0, 0, -1.0f);
				triples[m].emplace_back(0, 1, -2.0f);
				for (std::size_t i = 1; i < this->_config.N - 1; ++i)
				{
					triples[m].emplace_back(i, i - 1, T(1.1) * static_cast<T>(i));
					triples[m].emplace_back(i, i, T(1.0) * static_cast<T>(i));
					triples[m].emplace_back(i, i + 1, T(1.2) * static_cast<T>(i));
				}
				triples[m].emplace_back(this->_config.N - 1, this->_config.N - 2, T(-3.0));
				triples[m].emplace_back(this->_config.N - 1, this->_config.N - 1, T(-4.0));
			}
			A = SparseCube(triples, this->_config.N, this->_config.N);

			std::cout << "creating vector... ";
			u = la::RandomGaussian<T, ProviderT>(this->_config.N, this->_config.N, this->_config.N);

			std::cout << "creating result... ";
			result = Cube(this->_config.N, this->_config.N, this->_config.N);

			std::cout << "done!" << std::endl;
		}

		inline void RunImpl() noexcept
		{
			A.BatchedMultiply(result, u, workBuffer, true);
			if constexpr (OnDevice<ProviderT>())
				la::device::Synchronize<ProviderT>();
		}
		inline void PreRunImpl() noexcept {}
		inline void PostRunImpl() noexcept {}

		inline void OnEndImpl() noexcept {}

	private:
		SparseCube A {};
		Cube u {};
		Cube result {};
		Vector<T, ProviderT> workBuffer {};
	};
}	 // namespace la::perf

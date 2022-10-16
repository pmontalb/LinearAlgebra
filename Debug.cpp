
#include "Solvers/QrDenseSolver.h"
#include "Solvers/LuDenseSolver.h"

template<la::Provider Provider>
void lu()
{
	auto A = la::RandomGaussian<float, Provider>(10, 10, 1234);
	for (std::size_t i = 0; i < A.Rows(); ++i)
		A(i, i) += 10.0f;

	std::cout << A << std::endl;
	la::LuDenseSolver<float, Provider> solver;
	solver.Precompute(A);

	la::Matrix<float, Provider> b(10, 1, 1.0);
	std::cout << "b=" << std::endl << b << std::endl;
	solver.Solve(b);
	std::cout << "x=" << std::endl << b << std::endl;

	std::cout << "mult=" << std::endl << A.Multiply(b) << std::endl;

	la::Matrix<float, Provider> c = la::RandomGaussian<float, Provider>(A.Rows(), 3, 1234);
	std::cout << "c=" << std::endl << c << std::endl;
	solver.Solve(c);
	std::cout << "x=" << std::endl << c << std::endl;

	std::cout << "mult=" << std::endl << A.Multiply(c) << std::endl;
}

template<la::Provider Provider>
void qr()
{
	auto A = la::RandomGaussian<float, Provider>(10, 10, 1234);
	for (std::size_t i = 0; i < A.Rows(); ++i)
		A(i, i) += 10.0f;

	std::cout << A << std::endl;
	la::QrDenseSolver<float, Provider> solver;
	solver.Precompute(A);

	la::Matrix<float, Provider> b(10, 1, 1.0);
	std::cout << "b=" << std::endl << b << std::endl;
	solver.Solve(b);
	std::cout << "x=" << std::endl << b << std::endl;

	std::cout << "mult=" << std::endl << A.Multiply(b) << std::endl;

	la::Matrix<float, Provider> c = la::RandomGaussian<float, Provider>(A.Rows(), 3, 1234);
	std::cout << "c=" << std::endl << c << std::endl;
	solver.Solve(c);
	std::cout << "x=" << std::endl << c << std::endl;

	std::cout << "mult=" << std::endl << A.Multiply(c) << std::endl;
}

int main()
{
	static constexpr auto Provider = la::Provider::OpenBlas;
	lu<Provider>();
	qr<Provider>();

	return 0;
}

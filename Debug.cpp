
#include "SparseMatrix.h"

int main()
{
	static constexpr auto Provider = la::Provider::Mkl;
	using SM = la::SparseMatrix<float, Provider>;
	SM m;

	std::vector<typename SM::SparseKeyValueTriple> triples;
	std::size_t N = 10;

	triples.emplace_back(0, 0, -1.0);
	triples.emplace_back(0, 1, -2.0);
	for (std::size_t i = 1; i < N - 1; ++i)
	{
		triples.emplace_back(i, i - 1, 1.1 * static_cast<double>(i));
		triples.emplace_back(i, i, 1.0 * static_cast<double>(i));
		triples.emplace_back(i, i + 1, 1.2 * static_cast<double>(i));
	}
	triples.emplace_back(N - 1, N - 2, -3.0);
	triples.emplace_back(N - 1, N - 1, -4.0);

	m = SM(triples, N, N);
	std::cout << m << std::endl;

	auto dm = m.AsDense();
	std::cout << dm << std::endl;

	auto v = la::RandomGaussian<float, Provider>(m.Rows());
	std::cout << v << std::endl;

	auto x1 = m * v;
	auto x2 = dm * v;
	std::cout << x1 << std::endl;
	std::cout << x2 << std::endl;

	auto mm = m * dm;
	auto mm2 = dm * dm;
	std::cout << mm << std::endl;
	std::cout << mm2 << std::endl;
}

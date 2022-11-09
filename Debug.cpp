
#include "Cube.h"
#include "SparseCube.h"

int main()
{
	using Real = float;
//	static constexpr auto Provider = la::defaultProvider;
		static constexpr auto Provider = la::Provider::Mkl;
//	static constexpr auto Provider = la::Provider::cuBlas;

	static constexpr auto M = 3;
	static constexpr auto N = 10;
	using sm = la::SparseMatrix<Real, Provider>;
	std::vector<std::vector<typename sm::SparseKeyValueTriple>> triples(M);
	for (std::size_t m = 0; m < M; ++m)
	{
		triples[m].emplace_back(0, 0, -1.0f);
		triples[m].emplace_back(0, 1, -2.0f);
		for (std::size_t i = 1; i < N - 1; ++i)
		{
			triples[m].emplace_back(i, i - 1, 1.1f * static_cast<float>(i));
			triples[m].emplace_back(i, i, 1.0f * static_cast<float>(i));
			triples[m].emplace_back(i, i + 1, 1.2f * static_cast<float>(i));
		}
		triples[m].emplace_back(N - 1, N - 2, -3.0f);
		triples[m].emplace_back(N - 1, N - 1, -4.0f);
	}
	auto sc = la::SparseCube<Real, Provider>(triples, N, N);
	std::cout << sc << std::endl;

	la::Cube<Real, Provider> C(N, N, M);
	C.RandomGaussian();

	const auto m = sc * C;
	for (std::size_t k = 0; k < C.Matrices(); ++k)
	{
		const auto m2 = sc.GetMatrix(k) * C.GetMatrix(k);
//		std::cout << m.GetMatrix(k) << std::endl;
//		std::cout << m2 << std::endl;
		const auto err = m2 - m.GetMatrix(k);
				std::cout << "k=" << k << std::endl << err << std::endl;
	}

	la::Matrix<Real, Provider> u(N, M);
	u.RandomGaussian();

	const auto m2 = sc * u;
	for (std::size_t k = 0; k < sc.Matrices(); ++k)
	{
		const auto m3 = sc.GetMatrix(k) * u.Column(k);
		const auto err = m3 - m2.Column(k);
		std::cout << "k=" << k << std::endl << err << std::endl << std::endl;
	}
}

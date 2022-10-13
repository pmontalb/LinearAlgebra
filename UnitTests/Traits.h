
#pragma once

template<typename T>
struct Traits;

template<>
struct Traits<float>
{
	static constexpr float tolerance = 1e-7f;
};

template<>
struct Traits<double>
{
	static constexpr double tolerance = 1e-12;
};

template<>
struct Traits<int>
{
	static constexpr int tolerance = 0;
};


#pragma once

#include "Enums/Provider.h"

namespace la::routines::cuda
{
	static constexpr auto ProviderT = la::Provider::cuBlas;
}

#define COMMA ,

#define REGISTER_TEMPLATE(EXTERN, FUNCTION, ARG1, ...) \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>& __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>& __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>& __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_2(EXTERN, FUNCTION, ARG1, ARG2, ...) \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>& __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>& __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>& __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_1_1(EXTERN, FUNCTION, ARG1, ...) \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, int __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, float __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, double __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, unsigned char __VA_ARGS__)

#define REGISTER_TEMPLATE_1_2(EXTERN, FUNCTION, ARG1, ...) \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, int, int __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, float, float __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, double, double __VA_ARGS__);\
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, unsigned char, unsigned char __VA_ARGS__)

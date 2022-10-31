
#pragma once

#include "Enums/Provider.h"

namespace la::routines::cuda
{
	static constexpr auto ProviderT = la::Provider::cuBlas;
}

#define COMMA ,

#define REGISTER_TEMPLATE_FP_ONLY(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                         \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>& __VA_ARGS__);                                                                                                                               \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>& __VA_ARGS__)

#define REGISTER_TEMPLATE_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ...)                                                                                                                                 \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>& __VA_ARGS__);                                                                                                     \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>& __VA_ARGS__)

#define REGISTER_TEMPLATE_1_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                     \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, float __VA_ARGS__);                                                                                                                        \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, double __VA_ARGS__)

#define REGISTER_TEMPLATE_1_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                     \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, float, float __VA_ARGS__);                                                                                                                 \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, double, double __VA_ARGS__)

#define REGISTER_TEMPLATE_3_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                           \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>& __VA_ARGS__);                                                                           \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>& __VA_ARGS__)

#define REGISTER_TEMPLATE_3_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                         \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>&, float __VA_ARGS__);                                                                    \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>&, double __VA_ARGS__)

#define REGISTER_TEMPLATE_2_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ...)                                                                                                                               \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, float __VA_ARGS__);                                                                                              \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, double __VA_ARGS__)

#define REGISTER_TEMPLATE_2_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ...)                                                                                                                             \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, __VA_ARGS__, float, float);                                                                                      \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, __VA_ARGS__, double, double)

#define REGISTER_TEMPLATE_3_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                         \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>&, float __VA_ARGS__);                                                                    \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>&, double __VA_ARGS__)

#define REGISTER_TEMPLATE_3_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                       \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>&, __VA_ARGS__, float, float);                                                            \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>&, __VA_ARGS__, double, double)

#define REGISTER_TEMPLATE_3_X_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                       \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>&, __VA_ARGS__, float);                                                                   \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>&, __VA_ARGS__, double)

#define REGISTER_TEMPLATE_RET_1_FP_ONLY(EXTERN, FUNCTION, RET, ARG1, ...)                                                                                                                              \
	EXTERN template bool FUNCTION(RET, ARG1<MathDomain::Float>& __VA_ARGS__);                                                                                                                          \
	EXTERN template bool FUNCTION(RET, ARG1<MathDomain::Double>& __VA_ARGS__)

#define REGISTER_TEMPLATE_RETX_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                  \
	EXTERN template bool FUNCTION(float&, ARG1<MathDomain::Float>& __VA_ARGS__);                                                                                                                       \
	EXTERN template bool FUNCTION(double&, ARG1<MathDomain::Double>& __VA_ARGS__)

#define REGISTER_TEMPLATE_RETXX_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                  \
	EXTERN template bool FUNCTION(float&, float&, ARG1<MathDomain::Float>& __VA_ARGS__);                                                                                                                       \
	EXTERN template bool FUNCTION(double&, double&, ARG1<MathDomain::Double>& __VA_ARGS__)

#define REGISTER_TEMPLATE_4_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ARG4, ...)                                                                                                                     \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>&, ARG4<MathDomain::Float>& __VA_ARGS__);                                                 \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>&, ARG4<MathDomain::Double>& __VA_ARGS__)

#define REGISTER_TEMPLATE_4_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ARG4, ...)                                                                                                                     \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>&, ARG4<MathDomain::Float>& __VA_ARGS__, float, float);                                                 \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>&, ARG4<MathDomain::Double>& __VA_ARGS__, double, double)

#define REGISTER_TEMPLATE_5_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ARG4, ARG5, ...)                                                                                                                       \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Float>&, ARG2<MathDomain::Float>&, ARG3<MathDomain::Float>&, ARG4<MathDomain::Float>&, ARG5<MathDomain::Float>& __VA_ARGS__, float, float);                                                            \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Double>&, ARG2<MathDomain::Double>&, ARG3<MathDomain::Double>&, ARG4<MathDomain::Double>&, ARG5<MathDomain::Double>& __VA_ARGS__, double, double);


#define REGISTER_TEMPLATE(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                                 \
	REGISTER_TEMPLATE_FP_ONLY(EXTERN, FUNCTION, ARG1, __VA_ARGS__);                                                                                                                                    \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>& __VA_ARGS__);                                                                                                                                 \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_2(EXTERN, FUNCTION, ARG1, ARG2, ...)                                                                                                                                         \
	REGISTER_TEMPLATE_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, __VA_ARGS__);                                                                                                                            \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>& __VA_ARGS__);                                                                                                         \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_1_1(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                             \
	REGISTER_TEMPLATE_1_1_FP_ONLY(EXTERN, FUNCTION, ARG1, __VA_ARGS__);                                                                                                                                \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, int __VA_ARGS__);                                                                                                                            \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, unsigned char __VA_ARGS__)

#define REGISTER_TEMPLATE_1_2(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                             \
	REGISTER_TEMPLATE_1_2_FP_ONLY(EXTERN, FUNCTION, ARG1, __VA_ARGS__);                                                                                                                                \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, int, int __VA_ARGS__);                                                                                                                       \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, unsigned char, unsigned char __VA_ARGS__)

#define REGISTER_TEMPLATE_3(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                                   \
	REGISTER_TEMPLATE_3_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, __VA_ARGS__);                                                                                                                      \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>& __VA_ARGS__);                                                                                 \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_3_1(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                                 \
	REGISTER_TEMPLATE_3_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, __VA_ARGS__);                                                                                                                    \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>&, int __VA_ARGS__);                                                                            \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>&, unsigned char __VA_ARGS__)

#define REGISTER_TEMPLATE_2_1(EXTERN, FUNCTION, ARG1, ARG2, ...)                                                                                                                                       \
	REGISTER_TEMPLATE_2_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, __VA_ARGS__);                                                                                                                          \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, int __VA_ARGS__);                                                                                                    \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, unsigned char __VA_ARGS__)

#define REGISTER_TEMPLATE_2_X_2(EXTERN, FUNCTION, ARG1, ARG2, ...)                                                                                                                                     \
	REGISTER_TEMPLATE_2_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, __VA_ARGS__);                                                                                                                        \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, __VA_ARGS__, int, int);                                                                                              \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, __VA_ARGS__, unsigned char, unsigned char)

#define REGISTER_TEMPLATE_3_1(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                                 \
	REGISTER_TEMPLATE_3_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, __VA_ARGS__);                                                                                                                    \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>&, int __VA_ARGS__);                                                                            \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>&, unsigned char __VA_ARGS__)

#define REGISTER_TEMPLATE_3_X_2(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                               \
	REGISTER_TEMPLATE_3_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, __VA_ARGS__);                                                                                                                  \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>&, __VA_ARGS__, int, int);                                                                      \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>&, __VA_ARGS__, unsigned char, unsigned char)

#define REGISTER_TEMPLATE_3_X_1(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ...)                                                                                                                               \
	REGISTER_TEMPLATE_3_X_1_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG3, __VA_ARGS__);                                                                                                                  \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>&, __VA_ARGS__, int);                                                                           \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>&, __VA_ARGS__, unsigned char)

#define REGISTER_TEMPLATE_RET_1(EXTERN, FUNCTION, RET, ARG1, ...)                                                                                                                                      \
	REGISTER_TEMPLATE_RET_1_FP_ONLY(EXTERN, FUNCTION, RET, ARG1, __VA_ARGS__);                                                                                                                         \
	EXTERN template bool FUNCTION(RET, ARG1<MathDomain::Int>& __VA_ARGS__);                                                                                                                            \
	EXTERN template bool FUNCTION(RET, ARG1<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_RETX_1(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                          \
	REGISTER_TEMPLATE_RETX_1_FP_ONLY(EXTERN, FUNCTION, ARG1, __VA_ARGS__);                                                                                                                             \
	EXTERN template bool FUNCTION(int&, ARG1<MathDomain::Int>& __VA_ARGS__);                                                                                                                           \
	EXTERN template bool FUNCTION(unsigned char&, ARG1<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_RETXX_1(EXTERN, FUNCTION, ARG1, ...)                                                                                                                                          \
	REGISTER_TEMPLATE_RETXX_1_FP_ONLY(EXTERN, FUNCTION, ARG1, __VA_ARGS__);                                                                                                                             \
	EXTERN template bool FUNCTION(int&, int&, ARG1<MathDomain::Int>& __VA_ARGS__);                                                                                                                           \
	EXTERN template bool FUNCTION(unsigned char&, unsigned char&, ARG1<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_4(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ARG4, ...)                                                                                                                             \
	REGISTER_TEMPLATE_4_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG4, __VA_ARGS__);                                                                                                                      \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>&, ARG4<MathDomain::Int>& __VA_ARGS__);                                                         \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>&, ARG4<MathDomain::UnsignedChar>& __VA_ARGS__)

#define REGISTER_TEMPLATE_4_X_2(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ARG4, ...)                                                                                                                             \
	REGISTER_TEMPLATE_4_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG4, __VA_ARGS__);                                                                                                                      \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>&, ARG4<MathDomain::Int>& __VA_ARGS__, int, int);                                                         \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>&, ARG4<MathDomain::UnsignedChar>& __VA_ARGS__, unsigned char, unsigned char)


#define REGISTER_TEMPLATE_5_X_2(EXTERN, FUNCTION, ARG1, ARG2, ARG3, ARG4, ARG5, ...) \
    REGISTER_TEMPLATE_5_X_2_FP_ONLY(EXTERN, FUNCTION, ARG1, ARG2, ARG4, ARG5, __VA_ARGS__);                                                                                 \
	EXTERN template bool FUNCTION(ARG1<MathDomain::Int>&, ARG2<MathDomain::Int>&, ARG3<MathDomain::Int>&, ARG4<MathDomain::Int>&, ARG5<MathDomain::Int>& __VA_ARGS__, int, int);                                                            \
	EXTERN template bool FUNCTION(ARG1<MathDomain::UnsignedChar>&, ARG2<MathDomain::UnsignedChar>&, ARG3<MathDomain::UnsignedChar>&, ARG4<MathDomain::UnsignedChar>&, ARG5<MathDomain::UnsignedChar>& __VA_ARGS__, unsigned char, unsigned char)

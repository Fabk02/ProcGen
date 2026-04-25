#ifndef INTERPOLATION_UTILS_HPP
#define INTERPOLATION_UTILS_HPP

#include "concepts.hpp"
#include <array>
#include <cstddef>
#include <iterator>
#include <ranges>


template<typename T>
inline T lerp(const T& lo, const T& hi, const T& t){
    return lo*(1-t) + hi*t;
}

template<typename DATA, std::size_t N, RangeOf<DATA> ValuedCell>
requires std::ranges::sized_range<ValuedCell>
std::array<DATA, N/2> multi_lerp(const ValuedCell& valued_cell, const DATA& coord){
    
    static_assert(N%2==0, "function callable only on even number of dimensions");
    static_assert(std::size(valued_cell) == N, "cell of wrong dimension");

    std::array<DATA, N/2> lerped_array;
    for (size_t idx{0}; idx<N; idx+=2) {
        lerped_array[idx] = lerp(valued_cell[idx], valued_cell[idx+1], coord);    
    }

    return lerped_array;
}

template<typename T>
requires std::convertible_to<T, double>
T wrap(T coord, size_t edge){
    if constexpr (std::floating_point<T>){
        T n = static_cast<T>(edge);
        T mod = fmod(fmod(coord, n) + n, n);
        return mod;
    } else {
        T n = static_cast<T>(edge);
        return ((coord % n) + n) % n;
    }
}

#endif
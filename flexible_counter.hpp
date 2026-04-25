#include "concepts.hpp"
#include "assert.h"
#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <stdexcept>

template<typename Func, SizeTRange Ar, SizeTRange Ref>
requires std::equality_comparable_with<std::ranges::range_value_t<Ar>, std::ranges::range_value_t<Ref>> && std::invocable<Func, Ar>
void counter(Ar& ar, const Ref& ref, size_t pos, Func fn){
    
    if (std::size(ar) < std::size(ref)) {
        throw std::invalid_argument("counter smaller than reference container");
    }

    size_t N = std::size(ref);
    ++ar[pos];

    if (ar[pos]==ref[pos]) {
        ar[pos] = 0;
        if (pos == N-1) {
            return;
        } else {
            return counter(ar, ref, ++pos, fn);
        }
    }

    fn(ar);

    return counter(ar, ref, 0, fn); 
}

template<typename Func, SizeTRange Ar, SizeTRange Ref>
requires std::equality_comparable_with<std::ranges::range_value_t<Ar>, std::ranges::range_value_t<Ref>> && std::invocable<Func, Ar>
void start_counter(Ar ar, const Ref& ref, size_t pos, Func fn){

    if (std::size(ar) < std::size(ref)) {
        throw std::invalid_argument("counter smaller than reference container");
    }

    fn(ar);
    return counter(ar, ref, pos, fn);
}
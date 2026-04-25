#ifndef CONCEPTS_HPP
#define CONCEPTS_HPP

#include <ranges>
#include <concepts>

template <typename T, typename V>
concept RangeOf =   std::ranges::random_access_range<T> &&
                    std::convertible_to<std::ranges::range_value_t<T>,V>;


template<typename T>
concept DoubleRange = RangeOf<T, double>;

template<typename T>
concept SizeTRange = RangeOf<T, size_t>;

#endif
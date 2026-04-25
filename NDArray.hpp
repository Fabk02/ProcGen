#ifndef NDARRAY_HPP
#define NDARRAY_HPP

// convention: everything in snake case

#include "interpolation_utils.hpp"
#include "flexible_counter.hpp"
#include "concepts.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <sys/stat.h>
#include <type_traits>
#include <utility>
#include <vector>
#include <functional>

template<typename DATA, std::size_t InDim, std::size_t N>
//compute the shrinking as a sequence of lerp on all the coordinates
auto single_level_shrink(const std::array<DATA, InDim>& valued_cell, const std::array<DATA, N>& t_param_array, size_t idx){
    static_assert(InDim % 2 == 0, "function callable only on even number of dimensions");
    //If is the last coordinate return the final shrinked value
    if constexpr (InDim == 2) {
        return lerp(valued_cell[0], valued_cell[1], t_param_array[idx]);
    //If is not the last coordinate compute the level's shrinking and pass the just computed level to be 
    //shrinked again
    } else {
        constexpr size_t OutDim = InDim/2;
        std::array<DATA, OutDim> next_level_to_shrink{multi_lerp<DATA, InDim>(valued_cell, t_param_array[idx])};
        idx++;
        return single_level_shrink(next_level_to_shrink, t_param_array, idx);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Interface
// ─────────────────────────────────────────────────────────────────────────────

template<typename DATA, size_t... Dimensions>
class NDLatticePBC {
private:
    static constexpr size_t LATTICE_DIMS = sizeof...(Dimensions);
    static constexpr size_t CELL_SIZE = 1 << LATTICE_DIMS;
    static constexpr size_t TOTAL_SIZE{((Dimensions)*...)};
    static constexpr std::array<size_t, LATTICE_DIMS> shape = {Dimensions ...};
    
    static constexpr std::array<size_t, LATTICE_DIMS> computeStrides(){
        std::array<size_t, LATTICE_DIMS> strides{};

        //the last coordinate advances always by one
        strides[LATTICE_DIMS-1] = 1;

        //compute the advance of all the other coords based on how big were the previous ones
        for (std::make_signed_t<size_t> coord = LATTICE_DIMS -2; coord >= 0; --coord) {

            //the new coord advance of a value given by the cumulative size of the previous coords
            strides[coord] = strides[coord+1]*shape[coord+1];
        }
        return strides;
    }

    static constexpr std::array<size_t, LATTICE_DIMS> strides = computeStrides();
    
    /* return the flat index to access data */
    template<SizeTRange Point>
    static size_t get_flat_idx(const Point& lattice_point);

    //How to transform the lerp parameter
    std::function<DATA(double)> transform_t;

    std::array<DATA, CELL_SIZE> last_generated_cell{};

    double compute_offset_and_transform(const double coord) const {
        double min = std::floor(coord);
        double offset = coord-min;
        return transform_t(offset);
    }

    std::vector<DATA> data;


public:
    //Initialize the lattice with all cells having the same value
    NDLatticePBC(const DATA& value, std::function<DATA(double)> transform_t);
    
    //Initialize the lattice evaluating a function at each point
    //The value is point dependent
    template<typename Func>
    requires std::invocable<Func, std::array<size_t, LATTICE_DIMS>> &&
    std::convertible_to<std::invoke_result_t<Func, std::array<size_t, LATTICE_DIMS>>, DATA>
    NDLatticePBC(Func&& data_gen_func, std::function<DATA(double)> transform_t);
    
    //Initialize the lattice evaluating a function at each point
    //The value is not point dependent
    template<typename Func>
    requires std::invocable<Func> &&
    std::convertible_to<std::invoke_result_t<Func>, DATA>
    NDLatticePBC(Func&& data_gen_func, std::function<DATA(double)> transform_t);
    
    //Regenerate the lattice with all cells having the same value
    void regenerate_data(const DATA& value);
    
    //Regenerate the lattice evaluating a function at each point
    //The value is point dependent
    template<typename Func>
    requires std::invocable<Func, std::array<size_t, LATTICE_DIMS>> &&
    std::convertible_to<std::invoke_result_t<Func, std::array<size_t, LATTICE_DIMS>>, DATA>
    void regenerate_data(Func&& data_gen_func);
    
    //Initialize the lattice evaluating a function at each point
    //The value is not point dependent
    template<typename Func>
    requires std::invocable<Func> &&
    std::convertible_to<std::invoke_result_t<Func>, DATA>
    void regenerate_data(Func&& data_gen_func);

    /* Access data
    Values outside the principal lattice are wrapped around
    Wrapping happens also in writing
    No input check is done*/
    template<SizeTRange Point>
    const DATA& operator[](const Point& point) const;

    template<SizeTRange Point>
    DATA& operator[](const Point& point);

    /* Change the lerp transformation */
    void set_lerp_transformation(std::function<DATA(double)> rule) {transform_t = rule;}

    /* Get the values of the lattice points of the cell surrounding the selected point
    If a lattice point is selected the cell returned has the selected point as the "lowest coordinate point" in the cell
    the output array is ready to be shrinked, so the first pair of values are associated with 
    corners that share all the same coords but the first one, and same for each subsequent coords
    Override the value of the last generated cell*/
    template<DoubleRange Point>
    std::array<DATA,CELL_SIZE> generate_valued_cell(const Point& point) const;

    /* Compute the value of a non lattice point based on the corners of its cell
    The shrinking is done using the lerp stored internally.
    The shrinking is done recursively on levels:
        - level 0: apply lerp pairwise to the elements of the valued cell
            ex: {el1,el2,el3,el4} -> {lerp(el1,el2),lerp(el3,el4)} = {new1,new2}
        - level 1 ... n: apply the same reasoning to each level
            ex: {new1, new2} -> lerp(new1,new2)
    Each level has a different parameter for the lerp: the parameter array is computed calculating the offset
    of the point coordinate wrt the lowest corner of its surrounding cell and applying transform_t
    Each level uses the parameter corresponding to the level (ex. level 0 uses param_array[0]).
    Flag true: generate a new valued cell, save it internally and use this to shrink
    Flag false: do not generate a new cell and use the one stored internally */
    template<DoubleRange Point>
    DATA shrink(const Point& point, bool generate_new_cell = true);
};

// ─────────────────────────────────────────────────────────────────────────────
// Implementation
// ─────────────────────────────────────────────────────────────────────────────

template<typename DATA, size_t... Dimensions>
template<SizeTRange Point>
size_t NDLatticePBC<DATA, Dimensions...>::get_flat_idx(const Point& lattice_point){
    size_t flat_idx{0};
    
    std::array<size_t, LATTICE_DIMS> wrapped_lattice_point{};
    for (size_t coord{0}; coord < LATTICE_DIMS; ++coord) {

        //wrap the coordinate
        wrapped_lattice_point[coord] = wrap(lattice_point[coord], shape[coord]);
        
        //increase the flat index
        flat_idx += wrapped_lattice_point[coord] * strides[coord];
    }
    
    return flat_idx;
}

template<typename DATA, size_t... Dimensions>
NDLatticePBC<DATA, Dimensions...>::NDLatticePBC(const DATA& value, std::function<DATA(double)> transform_t): transform_t(transform_t){
    data.reserve(TOTAL_SIZE);
    regenerate_data(value);
}

template<typename DATA, size_t... Dimensions>
template<typename Func>
requires std::invocable<Func, std::array<size_t, NDLatticePBC<DATA, Dimensions...>::LATTICE_DIMS>> &&
std::convertible_to<std::invoke_result_t<Func, std::array<size_t, NDLatticePBC<DATA, Dimensions...>::LATTICE_DIMS>>, DATA>
NDLatticePBC<DATA, Dimensions...>::NDLatticePBC(Func&& data_gen_func, std::function<DATA(double)> transform_t): transform_t(transform_t){
    data.reserve(TOTAL_SIZE);
    regenerate_data(data_gen_func);
}

//Initialize the lattice evaluating a function at each point
//The value is not point dependent
template<typename DATA, size_t... Dimensions>
template<typename Func>
requires std::invocable<Func> &&
std::convertible_to<std::invoke_result_t<Func>, DATA>
NDLatticePBC<DATA, Dimensions...>::NDLatticePBC(Func&& data_gen_func, std::function<DATA(double)> transform_t): transform_t(transform_t){
    data.reserve(TOTAL_SIZE);
    regenerate_data(data_gen_func);

}

//Regenerate the lattice with all cells having the same value
template<typename DATA, size_t... Dimensions>
void NDLatticePBC<DATA, Dimensions...>::regenerate_data(const DATA& value){
    data.assign(TOTAL_SIZE, value);
}

//Regenerate the lattice evaluating a function at each point
//The value is point dependent
template<typename DATA, size_t... Dimensions>
template<typename Func>
requires std::invocable<Func, std::array<size_t, NDLatticePBC<DATA, Dimensions...>::LATTICE_DIMS>> &&
std::convertible_to<std::invoke_result_t<Func, std::array<size_t, NDLatticePBC<DATA, Dimensions...>::LATTICE_DIMS>>, DATA>
void NDLatticePBC<DATA, Dimensions...>::regenerate_data(Func&& data_gen_func){
    std::array<size_t, LATTICE_DIMS> ar = {};
    auto modify_element = [this, &data_gen_func](const std::array<size_t, LATTICE_DIMS>& point){
        size_t idx = get_flat_idx(point);
        data[idx] = data_gen_func(point);
    };
    start_counter(ar, shape, 0, modify_element);
}

//Initialize the lattice evaluating a function at each point
//The value is not point dependent
template<typename DATA, size_t... Dimensions>
template<typename Func>
requires std::invocable<Func> &&
std::convertible_to<std::invoke_result_t<Func>, DATA>
void NDLatticePBC<DATA, Dimensions...>::regenerate_data(Func&& data_gen_func){
    std::transform(data.begin(),data.end(),data.begin(),data_gen_func);
}

template<typename DATA, size_t... Dimensions>
template<SizeTRange Point>
const DATA& NDLatticePBC<DATA, Dimensions...>::operator[](const Point& point) const {
    return data[get_flat_idx(point)];
}

template<typename DATA, size_t... Dimensions>
template<SizeTRange Point>
DATA& NDLatticePBC<DATA, Dimensions...>::operator[](const Point& point) {
    return const_cast<DATA&>(std::as_const(*this)[point]);
}

template<typename DATA, size_t... Dimensions>
template<DoubleRange Point>
auto NDLatticePBC<DATA, Dimensions...>::generate_valued_cell(const Point& point) const -> std::array<DATA, CELL_SIZE>{

    //compute the lowest corner wrapping the coordinate and flooring it
    std::array<double, LATTICE_DIMS> lowest_corner{};

    for (size_t idx{0}; idx < point.size(); ++idx) {
        auto wrapped_coord = wrap(point[idx], shape[idx]);
        double floored_wrapped_coord = std::floor(wrapped_coord);
        lowest_corner[idx] = floored_wrapped_coord;
    }

    //get the lattice value for each corner surrounding the point
    std::array<double, LATTICE_DIMS> corner_coords{};

    //mask iterate through all corners position
    //ex. lattice dim=3 -> mask = 000, 001, 010, 011 ...
    for (size_t corner_mask{0}; corner_mask < CELL_SIZE; ++corner_mask) {

        //decode the mask unpacking its coordinates backwards
        //ex. 000 -> (0,0,0), 001 -> (1,0,0), 010 -> (0,1,0), 011 -> (1,1,0) ...
        for (size_t coord{0}; coord < LATTICE_DIMS; ++coord) {

            size_t offset{(corner_mask >> 1) & 1};
            size_t offsetted_coord{lowest_corner[coord] + offset};
            corner_coords[coord] = offsetted_coord;
        }

        //get the lattice value corresponding to each corner and update the internal saved cell
        last_generated_cell[corner_mask] = (*this)[corner_coords];
    }

    return last_generated_cell;
}

template<typename DATA, size_t... Dimensions>
template<DoubleRange Point>
DATA NDLatticePBC<DATA, Dimensions...>::shrink(const Point& point, bool generate_new_cell) {
    if (generate_new_cell){
        generate_valued_cell(point);
    }
    
    //conserve only the offset and transform the coords
    std::array<size_t, LATTICE_DIMS> only_offsetted_coords;
    std::transform(point.cbegin(), point.cend(), only_offsetted_coords.begin(), 
                    [this](const double coord){return compute_offset_and_transform(coord);});
    
    //shrink recursively the point until only one value remain
    return single_level_shrink(last_generated_cell, only_offsetted_coords, 0);    
}


#endif
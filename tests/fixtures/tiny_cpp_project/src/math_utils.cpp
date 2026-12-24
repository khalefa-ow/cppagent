#include "math_utils.h"

int sum_range(int a, int b) {
    int total = 0;
    for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
        total += i;
    }
    return total;
}

Point::Point(int x, int y) : x_(x), y_(y) {}

int Point::magnitude_squared() const {
    return x_ * x_ + y_ * y_;
}

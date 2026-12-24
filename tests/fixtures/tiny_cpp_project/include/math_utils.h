#pragma once

int sum_range(int a, int b);

class Point {
public:
    Point(int x, int y);
    int magnitude_squared() const;

private:
    int x_;
    int y_;
};

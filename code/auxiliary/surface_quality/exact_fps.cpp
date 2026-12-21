#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using Point = std::array<float, 3>;

struct Node {
    Point lower;
    Point upper;
    std::size_t start, stop, left = 0, right = 0;
    float farthest_distance = std::numeric_limits<float>::infinity();
    std::size_t farthest_index = 0;
};

class FarthestPoints {
  public:
    FarthestPoints(const float* input, std::size_t size)
        : points(size), order(size), nearest(size, std::numeric_limits<float>::infinity()) {
        for (std::size_t i = 0; i < size; ++i) {
            points[i] = {input[3*i], input[3*i + 1], input[3*i + 2]};
        }
        std::iota(order.begin(), order.end(), 0);
        build(0, size);
    }

    void sample(std::size_t count, std::size_t* ids) {
        ids[0] = 0;
        for (std::size_t i = 1; i < count; ++i) {
            update(0, points[ids[i - 1]]);
            ids[i] = nodes[0].farthest_index;
        }
    }

  private:
    std::vector<Point> points;
    std::vector<std::size_t> order;
    std::vector<float> nearest;
    std::vector<Node> nodes;

    std::size_t build(std::size_t start, std::size_t stop) {
        Node node{points[order[start]], points[order[start]], start, stop};
        for (std::size_t i = start; i < stop; ++i) {
            node.farthest_index = std::max(node.farthest_index, order[i]);
            for (std::size_t d = 0; d < 3; ++d) {
                const float x = points[order[i]][d];
                node.lower[d] = std::min(node.lower[d], x);
                node.upper[d] = std::max(node.upper[d], x);
            }
        }
        const std::size_t where = nodes.size();
        nodes.push_back(node);
        if (stop - start <= 32) return where;

        std::size_t split_axis = 0;
        for (std::size_t d = 1; d < 3; ++d) {
            if (node.upper[d] - node.lower[d] > node.upper[split_axis] - node.lower[split_axis]) {
                split_axis = d;
            }
        }
        const std::size_t middle = start + (stop - start) / 2;
        std::nth_element(order.begin() + start, order.begin() + middle, order.begin() + stop,
                         [&](std::size_t a, std::size_t b) {
                             return points[a][split_axis] < points[b][split_axis];
                         });
        const std::size_t left = build(start, middle);
        const std::size_t right = build(middle, stop);
        nodes[where].left = left;
        nodes[where].right = right;
        return where;
    }

    void update(std::size_t where, const Point& new_point) {
        Node& node = nodes[where];
        // Distance to the bounding box lower-bounds distances to every point inside.
        // At or above the cached maximum, no nearest distance can decrease.
        float lower_bound = 0;
        for (std::size_t d = 0; d < 3; ++d) {
            const float outside = std::max(0.0f, std::max(node.lower[d] - new_point[d],
                                                       new_point[d] - node.upper[d]));
            lower_bound += outside * outside;
        }
        if (lower_bound >= node.farthest_distance) return;

        if (node.left) {
            update(node.left, new_point);
            update(node.right, new_point);
            const Node& left = nodes[node.left];
            const Node& right = nodes[node.right];
            const bool choose_left = left.farthest_distance > right.farthest_distance ||
                (left.farthest_distance == right.farthest_distance &&
                 left.farthest_index > right.farthest_index);
            const Node& winner = choose_left ? left : right;
            node.farthest_distance = winner.farthest_distance;
            node.farthest_index = winner.farthest_index;
            return;
        }

        node.farthest_distance = -1;
        for (std::size_t i = node.start; i < node.stop; ++i) {
            const std::size_t id = order[i];
            float squared_distance = 0;
            for (std::size_t d = 0; d < 3; ++d) {
                const float diff = points[id][d] - new_point[d];
                squared_distance += diff * diff;
            }
            const float distance = nearest[id] = std::min(nearest[id], squared_distance);
            if (distance > node.farthest_distance ||
                (distance == node.farthest_distance && id > node.farthest_index)) {
                node.farthest_distance = distance;
                node.farthest_index = id;
            }
        }
    }
};
}

extern "C" int fps3(const float* points, std::size_t size, std::size_t take, std::size_t* ids) {
    if (!points || !ids || take == 0 || take > size) return 1;
    try {
        FarthestPoints engine(points, size);
        engine.sample(take, ids);
        return 0;
    } catch (...) {
        return 2;
    }
}

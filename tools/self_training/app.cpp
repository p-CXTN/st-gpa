// Greedy link-prediction helper for ST-GPA synthetic-edge self-training.
//
// For every graph partition the scores file lists the base classifier's per-node
// softmax confidence and, per class, the nodes predicted as that class ranked by
// descending confidence. This tool greedily proposes synthetic *intra-class*
// edges: within each class it connects the pair of nodes whose summed confidence
// is largest first, then the next largest, and so on, until ``target_num`` edges
// have been added or no within-class pair remains. Both directions of every new
// edge are emitted so the result can be concatenated to a directed edge list.
//
// The scores file is written by the Python side
// (``st_gpa.models.ensemble.write_scores_file``). One binary serves two
// invocation modes, distinguished by the argument count:
//
//   app <scores_file> <target_num> <partition_idx>   -- per-partition mode
//       writes <scores_file><partition_idx>.new.txt  (a single line)
//
//   app <scores_file> <target_num>                   -- all-partition mode
//       writes <scores_file>.new.txt                 (one line per partition)
//
// Each output line is whitespace-separated ``[u,v]`` tokens with no internal
// space -- a valid Python list literal -- both directions of each edge included.

#include <cstdio>
#include <fstream>
#include <iostream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Max-heap over (score, payload) pairs; larger score is popped first.
class PriorityQueue {
public:
    using Element = std::pair<double, std::tuple<int, int, int, int, int>>;

    void push(double priority, std::tuple<int, int, int, int, int> value) {
        pq.emplace(priority, value);
    }

    Element pop() {
        if (is_empty()) {
            throw std::runtime_error("Pop from an empty priority queue");
        }
        auto top = pq.top();
        pq.pop();
        return top;
    }

    bool is_empty() const { return pq.empty(); }

private:
    struct Compare {
        bool operator()(const Element &a, const Element &b) const {
            return a.first < b.first;  // larger priority comes first
        }
    };
    std::priority_queue<Element, std::vector<Element>, Compare> pq;
};

// Greedily add up to ``target_num`` intra-class edges for one partition.
//
// ``indices[c]`` holds the nodes predicted as class ``c``, already sorted by
// descending confidence; ``scores[n]`` is node ``n``'s confidence. A per-class
// local heap enumerates candidate pairs in (roughly) descending summed-score
// order, and a global heap selects the best class to draw from at each step.
void addEdges(const std::vector<std::vector<int>> &indices,
              const std::vector<double> &scores,
              int n_classes,
              int target_num,
              std::vector<std::tuple<int, int>> &new_edges) {
    std::vector<PriorityQueue> local_heaps(n_classes);
    PriorityQueue global_heap;

    // Seed the global heap with each class's best pair (its two top-confidence
    // nodes); the local heaps start empty. Every other pair is reached from this
    // one exactly once by the successor rules below -- e.g. (0,2) is (0,1)'s
    // "advance v" successor -- so no further pair needs to be seeded here.
    for (int i = 0; i < n_classes; ++i) {
        if (indices[i].size() < 2) {
            global_heap.push(-1, std::make_tuple(i, -1, -1, -1, -1));  // end token
            continue;
        }
        double largest_score = scores[indices[i][0]] + scores[indices[i][1]];
        global_heap.push(largest_score, std::make_tuple(i, 0, 1, indices[i][0], indices[i][1]));
    }

    for (int i = 0; i < target_num; ++i) {
        if (global_heap.is_empty()) {
            throw std::runtime_error("Global heap is empty");
        }

        auto [score, top_tuple] = global_heap.pop();
        if (score < 0) {
            break;  // only end tokens remain: every class is exhausted
        }

        int class_id, idx_u, idx_v, u, v;
        std::tie(class_id, idx_u, idx_v, u, v) = top_tuple;

        new_edges.emplace_back(u, v);
        new_edges.emplace_back(v, u);

        const std::vector<int> &cls = indices[class_id];
        // Advance the local frontier: the next candidate keeping idx_u fixed,
        // and -- when the gap is exactly two -- the one that closes idx_u's gap.
        if (static_cast<size_t>(idx_v + 1) < cls.size()) {
            double next_score = scores[cls[idx_u]] + scores[cls[idx_v + 1]];
            local_heaps[class_id].push(
                next_score, std::make_tuple(class_id, idx_u, idx_v + 1, cls[idx_u], cls[idx_v + 1]));
        }
        if ((idx_v - idx_u) == 2) {
            double next_score = scores[cls[idx_u + 1]] + scores[cls[idx_v]];
            local_heaps[class_id].push(
                next_score, std::make_tuple(class_id, idx_u + 1, idx_v, cls[idx_u + 1], cls[idx_v]));
        }

        // Promote this class's next-best pair back into the global heap.
        if (local_heaps[class_id].is_empty()) {
            global_heap.push(-1, std::make_tuple(class_id, -1, -1, -1, -1));
        } else {
            auto [next_score, next_tuple] = local_heaps[class_id].pop();
            global_heap.push(next_score, next_tuple);
        }
    }
}

// Write one partition's edges as a single line of whitespace-separated [u,v].
void writeEdgeLine(std::ostream &out, const std::vector<std::tuple<int, int>> &edges) {
    for (const auto &[a, b] : edges) {
        out << "[" << a << "," << b << "] ";
    }
    out << "\n";
}

// Parse the scores file into per-partition confidence vectors and class rankings.
//
// Format (produced by write_scores_file):
//   Tensor self.scores:
//   <p0 floats>            (one line per partition, space-separated)
//   ...
//   List of classwise_node_indices:
//   Partition 0:
//     Class 0: [i, j, ...]
//     ...
//   Partition 1:
//     ...
void parseScoresFile(const std::string &file_path,
                     std::vector<std::vector<double>> &scores,
                     std::vector<std::vector<std::vector<int>>> &classwise) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open scores file: " + file_path);
    }

    std::string line;
    bool reading_scores = false;
    bool reading_indices = false;
    while (std::getline(file, line)) {
        if (line.find("Tensor self.scores") != std::string::npos) {
            reading_scores = true;
            reading_indices = false;
            continue;
        }
        if (line.find("List of classwise_node_indices") != std::string::npos) {
            reading_scores = false;
            reading_indices = true;
            continue;
        }

        if (reading_scores && !line.empty()) {
            std::istringstream iss(line);
            std::vector<double> row;
            double value;
            while (iss >> value) {
                row.push_back(value);
            }
            scores.push_back(row);
        }

        if (reading_indices && !line.empty()) {
            if (line.find("Partition") != std::string::npos) {
                classwise.emplace_back();
            } else if (line.find("Class") != std::string::npos) {
                size_t start = line.find('[');
                size_t end = line.find(']');
                if (start != std::string::npos && end != std::string::npos) {
                    std::string body = line.substr(start + 1, end - start - 1);
                    std::istringstream iss(body);
                    std::vector<int> row;
                    int value;
                    while (iss >> value) {
                        row.push_back(value);
                        if (iss.peek() == ',') {
                            iss.ignore();
                        }
                    }
                    classwise.back().push_back(row);
                }
            }
        }
    }
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <scores_file> <target_num> [partition_idx]" << std::endl;
        return 1;
    }

    const std::string file_path = argv[1];
    const int target_num = std::stoi(argv[2]);
    const bool per_partition = (argc >= 4);
    const int partition_idx = per_partition ? std::stoi(argv[3]) : -1;

#ifdef _OPENMP
    printf("Link prediction running with up to %d OpenMP thread(s)\n", omp_get_max_threads());
#endif

    std::vector<std::vector<double>> scores;
    std::vector<std::vector<std::vector<int>>> classwise;
    try {
        parseScoresFile(file_path, scores, classwise);
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    if (scores.empty() || classwise.empty()) {
        std::cerr << "Error: scores file held no partitions" << std::endl;
        return 1;
    }
    const size_t n_partitions = scores.size();
    const int n_classes = static_cast<int>(classwise[0].size());

    if (per_partition) {
        if (partition_idx < 0 || static_cast<size_t>(partition_idx) >= n_partitions) {
            std::cerr << "Error: partition index " << partition_idx
                      << " out of range (have " << n_partitions << ")" << std::endl;
            return 1;
        }
        std::vector<std::tuple<int, int>> new_edges;
        addEdges(classwise[partition_idx], scores[partition_idx], n_classes, target_num, new_edges);

        const std::string out_path = file_path + std::to_string(partition_idx) + ".new.txt";
        std::ofstream out(out_path);
        if (!out.is_open()) {
            std::cerr << "Error: could not open output file: " << out_path << std::endl;
            return 1;
        }
        writeEdgeLine(out, new_edges);
    } else {
        const std::string out_path = file_path + ".new.txt";
        std::ofstream out(out_path);
        if (!out.is_open()) {
            std::cerr << "Error: could not open output file: " << out_path << std::endl;
            return 1;
        }
        for (size_t p = 0; p < n_partitions; ++p) {
            std::vector<std::tuple<int, int>> new_edges;
            addEdges(classwise[p], scores[p], n_classes, target_num, new_edges);
            writeEdgeLine(out, new_edges);
        }
    }

    return 0;
}

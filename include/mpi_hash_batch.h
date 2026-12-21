#ifndef CDFCI_MPI_HASH_BATCH_H
#define CDFCI_MPI_HASH_BATCH_H

#include "mpi_utils.h"
#include "lib/robin_hood/robin_hood.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace cdfci_mpi
{

// Wire format of one H[j,p] contribution sent to the owner of j.
template <typename Det>
struct ColumnRecord
{
    static constexpr size_t bytes =
        determinant_bytes<Det>() + sizeof(int) + sizeof(double);

    static void append(std::vector<unsigned char> &buffer, const Det &target,
                       int selected_index, double hij)
    {
        const size_t offset = buffer.size();
        buffer.resize(offset + bytes);
        unsigned char *dst = buffer.data() + offset;
        pack_determinant(target, dst);
        std::memcpy(dst + determinant_bytes<Det>(), &selected_index, sizeof(int));
        std::memcpy(dst + determinant_bytes<Det>() + sizeof(int), &hij, sizeof(double));
    }

    static void read(const unsigned char *src, Det &target,
                     int &selected_index, double &hij)
    {
        target = unpack_determinant<Det>(src);
        std::memcpy(&selected_index, src + determinant_bytes<Det>(), sizeof(int));
        std::memcpy(&hij, src + determinant_bytes<Det>() + sizeof(int), sizeof(double));
    }
};

// Reuse transport storage across iterations. Check byte counts before passing
// them to MPI's int-count API; abort the communicator if a batch is too large.
class HashByteExchange
{
    std::vector<int> send_counts_, recv_counts_, send_displs_, recv_displs_;
    std::vector<unsigned char> packed_;
    std::vector<size_t> copy_offsets_;

    static int checked_count(size_t n, MPI_Comm comm)
    {
        if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            std::cerr << "MPI hash exchange exceeds the int-count limit; "
                         "reduce the coordinate batch size." << std::endl;
            MPI_Abort(comm, 1);
            throw std::overflow_error("MPI hash exchange int-count overflow.");
        }
        return static_cast<int>(n);
    }

public:
    // send[r] contains the bytes destined for rank r. Counts and displacements
    // below are byte counts because the transfer uses MPI_BYTE.
    void exchange(const std::vector<std::vector<unsigned char>> &send,
                  std::vector<unsigned char> &recv, MPI_Comm comm)
    {
        const size_t ranks = send.size();
        if (ranks == 1)
        {
            recv.assign(send.front().begin(), send.front().end());
            return;
        }
        send_counts_.resize(ranks);
        recv_counts_.resize(ranks);
        send_displs_.resize(ranks);
        recv_displs_.resize(ranks);
        size_t total_send = 0, total_recv = 0;
        for (size_t r = 0; r < ranks; ++r)
        {
            send_displs_[r] = checked_count(total_send, comm);
            send_counts_[r] = checked_count(send[r].size(), comm);
            total_send += send[r].size();
        }
        checked_count(total_send, comm);
        // Exchange sizes first so every rank can allocate its receive buffer.
        check(MPI_Alltoall(send_counts_.data(), 1, MPI_INT,
                          recv_counts_.data(), 1, MPI_INT, comm),
              "MPI_Alltoall hash batch counts");
        for (size_t r = 0; r < ranks; ++r)
        {
            recv_displs_[r] = checked_count(total_recv, comm);
            total_recv += static_cast<size_t>(recv_counts_[r]);
        }
        checked_count(total_recv, comm);
        // MPI_Alltoallv reads one contiguous segment per destination rank.
        packed_.resize(total_send);
        for (size_t r = 0; r < ranks; ++r)
            if (!send[r].empty())
                std::memcpy(packed_.data() + send_displs_[r], send[r].data(), send[r].size());
        recv.resize(total_recv);
        check(MPI_Alltoallv(packed_.empty() ? nullptr : packed_.data(),
                           send_counts_.data(), send_displs_.data(), MPI_BYTE,
                           recv.empty() ? nullptr : recv.data(),
                           recv_counts_.data(), recv_displs_.data(), MPI_BYTE, comm),
              "MPI_Alltoallv hash batch records");
    }

    // MPI_Alltoallv needs one contiguous byte range per destination rank.
    // Pack each rank's thread buffers in thread order into that range.
    void exchange_threaded(
        const std::vector<std::vector<std::vector<unsigned char>>> &thread_send,
        std::vector<unsigned char> &recv, MPI_Comm comm)
    {
        const size_t threads = thread_send.size();
        const size_t ranks = static_cast<size_t>(cdfci_mpi::size(comm));
        for (const auto &buffers : thread_send)
        {
            if (buffers.size() != ranks)
            {
                MPI_Abort(comm, 1);
                throw std::invalid_argument("Inconsistent MPI threaded buffer dimensions.");
            }
        }
        send_counts_.assign(ranks, 0);
        recv_counts_.assign(ranks, 0);
        send_displs_.assign(ranks, 0);
        recv_displs_.assign(ranks, 0);

        // Prefix sums give each (rank, thread) buffer a disjoint output range.
        copy_offsets_.resize(ranks * threads);
        size_t total_send = 0;
        for (size_t r = 0; r < ranks; ++r)
        {
            send_displs_[r] = checked_count(total_send, comm);
            for (size_t t = 0; t < threads; ++t)
            {
                copy_offsets_[r * threads + t] = total_send;
                total_send += thread_send[t][r].size();
            }
            send_counts_[r] = checked_count(
                total_send - static_cast<size_t>(send_displs_[r]), comm);
        }
        checked_count(total_send, comm);

        packed_.resize(total_send);
        // Use parallel copies only when the payload can offset thread startup.
        // Copy per (rank, thread) block, even when there are few ranks.
        constexpr size_t parallel_copy_min_bytes = 1024 * 1024;
        const bool parallel_copy = threads > 1 && total_send >= parallel_copy_min_bytes;
        const size_t blocks = ranks * threads;
        if (parallel_copy)
        {
#ifdef _OPENMP
#pragma omp parallel for num_threads(static_cast<int>(threads)) schedule(static)
#endif
            for (size_t block = 0; block < blocks; ++block)
            {
                const size_t r = block / threads;
                const size_t t = block % threads;
                const auto &src = thread_send[t][r];
                if (!src.empty())
                    std::memcpy(packed_.data() + copy_offsets_[block], src.data(), src.size());
            }
        }
        else
        {
            for (size_t block = 0; block < blocks; ++block)
            {
                const auto &src = thread_send[block % threads][block / threads];
                if (!src.empty())
                    std::memcpy(packed_.data() + copy_offsets_[block], src.data(), src.size());
            }
        }

        if (ranks == 1)
        {
            recv.assign(packed_.begin(), packed_.end());
            return;
        }

        check(MPI_Alltoall(send_counts_.data(), 1, MPI_INT,
                           recv_counts_.data(), 1, MPI_INT, comm),
              "MPI_Alltoall hash batch counts");
        size_t total_recv = 0;
        for (size_t r = 0; r < ranks; ++r)
        {
            recv_displs_[r] = checked_count(total_recv, comm);
            total_recv += static_cast<size_t>(recv_counts_[r]);
        }
        checked_count(total_recv, comm);
        recv.resize(total_recv);
        check(MPI_Alltoallv(
                  packed_.empty() ? nullptr : packed_.data(),
                  send_counts_.data(), send_displs_.data(), MPI_BYTE,
                  recv.empty() ? nullptr : recv.data(), recv_counts_.data(),
                  recv_displs_.data(), MPI_BYTE, comm),
              "MPI_Alltoallv threaded hash batch records");
    }
};

// Generate H[j,p] for selected p and pack each record for the rank owning j.
// The solver owns the MPI exchange; this class only prepares its send buffers.
template <typename H, typename W>
class ColumnSendPacker
{
    using det_type = typename W::key_type;
    int mpi_rank;
    int mpi_size;
    int omp_threads;
    int total_omp_workers;
    const std::vector<int> &rank_thread_offsets;

public:
    ColumnSendPacker(int rank, int ranks, int threads, int workers,
                     const std::vector<int> &offsets)
        : mpi_rank(rank), mpi_size(ranks), omp_threads(threads),
          total_omp_workers(workers), rank_thread_offsets(offsets) {}

    int record_bytes() const
    {
        return static_cast<int>(ColumnRecord<det_type>::bytes);
    }

private:
    // Pack each H[j,p] with its target j and selected-column index p for j's owner.
    void pack_column(const typename H::Column &column,
                     int selected_index,
                     std::vector<std::vector<unsigned char>> &send_buffers) const
    {
        for (const auto &entry : column)
        {
            const det_type &target = entry.first;
            double hij = entry.second;
            int target_owner = cdfci_mpi::owner(target, mpi_size);
            ColumnRecord<det_type>::append(send_buffers[static_cast<size_t>(target_owner)],
                                            target, selected_index, hij);
        }
    }

public:
    // Generate the selected Hamiltonian columns and group their records by
    // the rank owning target j. The caller sends these buffers via Alltoallv.
    void pack(H &h,
              const std::vector<det_type> &selected,
              std::vector<std::vector<unsigned char>> &send_buffers,
              std::vector<std::vector<std::vector<unsigned char>>> &thread_send_buffers,
              const std::vector<double> *diagonals = nullptr) const
    {
        if (send_buffers.size() != static_cast<size_t>(mpi_size))
            send_buffers.resize(static_cast<size_t>(mpi_size));
        for (auto &buffer : send_buffers)
            buffer.clear();

        // Rotate ownership across coordinates while keeping each pair unique.
        const size_t worker_count = static_cast<size_t>(total_omp_workers);
        const size_t pair_count = static_cast<size_t>(h.nelec) *
                                  static_cast<size_t>(h.nelec - 1) / 2;
        auto pair_worker = [&](int global_worker, size_t coordinate) {
            const size_t offset = ((coordinate % worker_count) *
                                   (pair_count % worker_count)) % worker_count;
            return static_cast<int>((static_cast<size_t>(global_worker) + worker_count - offset) % worker_count);
        };

        auto build_serial = [&]() {
            for (size_t p = 0; p < selected.size(); ++p)
            {
                det_type source = selected[p];
                int selected_index = static_cast<int>(p);

                // Diagonal and single-excitation terms are much smaller than the
                // double-excitation part, so assign them to one deterministic rank.
                if (mpi_rank == static_cast<int>(p % static_cast<size_t>(mpi_size)))
                {
                    typename H::Column serial_column = h.get_column_serial_part(source, diagonals ? &(*diagonals)[p] : nullptr);
                    pack_column(serial_column, selected_index, send_buffers);
                }

                const int pair_id = pair_worker(rank_thread_offsets[static_cast<size_t>(mpi_rank)], p);
                if (static_cast<size_t>(pair_id) < pair_count) {
                    typename H::Column parallel_column = h.get_column_parallel_part(source, pair_id, total_omp_workers);
                    pack_column(parallel_column, selected_index, send_buffers);
                }
            }
        };

#ifdef _OPENMP
        if (omp_threads <= 1)
        {
            build_serial();
            return;
        }

        thread_send_buffers.resize(static_cast<size_t>(omp_threads));
        for (auto &thread_buffers : thread_send_buffers)
        {
            thread_buffers.resize(static_cast<size_t>(mpi_size));
            for (auto &buffer : thread_buffers)
                buffer.clear();
        }

#pragma omp parallel for num_threads(omp_threads) schedule(static)
        for (int tid = 0; tid < omp_threads; ++tid)
        {
            const int global_tid =
                rank_thread_offsets[static_cast<size_t>(mpi_rank)] + tid;
            auto &local_send_buffers = thread_send_buffers[static_cast<size_t>(tid)];

            for (size_t p = 0; p < selected.size(); ++p)
            {
                det_type source = selected[p];
                int selected_index = static_cast<int>(p);

                // Keep the small diagonal/single part deterministic and unique.
                if (tid == 0
                    && mpi_rank == static_cast<int>(p % static_cast<size_t>(mpi_size)))
                {
                    typename H::Column serial_column = h.get_column_serial_part(source, diagonals ? &(*diagonals)[p] : nullptr);
                    pack_column(serial_column, selected_index, local_send_buffers);
                }

                const int pair_id = pair_worker(global_tid, p);
                if (static_cast<size_t>(pair_id) < pair_count) {
                    typename H::Column parallel_column = h.get_column_parallel_part(source, pair_id, total_omp_workers);
                    pack_column(parallel_column, selected_index, local_send_buffers);
                }
            }
        }

        // For threaded execution, exchange_threaded() joins these buffers.
#else
        build_serial();
#endif
    }
};

// Assemble one iteration's records on the rank that owns each target determinant.
// Each record holds (target j, selected column p, H_jp). prepare() computes both
// dz[j] += H_jp * dx[p] and exact_z[p] += H_jp * x[j] before flush() changes z.
// The caller has already updated x, which stays fixed during these two phases.
template <typename W>
class HashUpdateBatch
{
    using Det = typename W::key_type;
    using count_delta_type = typename W::count_delta_type;
    struct Entry
    {
        double x = 0.0;
        double old_z = 0.0;
        double dz = 0.0;
        bool keep = false;
    };
    using Map = robin_hood::unordered_flat_map<Det, Entry,
                                              typename W::hasher, typename W::key_equal>;
    struct Shard
    {
        Map pending;
        std::vector<size_t> offsets;
        std::vector<double> exact_z;
        std::vector<Det> kept;
        count_delta_type z_count_delta = 0;
    };
    std::vector<Shard> shards_;
    int worker_count_ = 1;

public:
    static constexpr size_t record_bytes = ColumnRecord<Det>::bytes;

    size_t prepare(const std::vector<unsigned char> &records,
                   const std::vector<double> &dx,
                   const std::vector<double> &x_new, double scale, double threshold,
                   const W &wf, int workers, std::vector<double> &exact_z)
    {
        if (threshold == 0.0)
            return prepare_impl<false>(records, dx, x_new, scale, threshold, wf, workers, exact_z);
        if (x_new.size() != dx.size())
            throw std::runtime_error("MPI hash batch coefficient size mismatch.");
        return prepare_impl<true>(records, dx, x_new, scale, threshold, wf, workers, exact_z);
    }

private:
    template <bool Compressed>
    size_t prepare_impl(const std::vector<unsigned char> &records,
                        const std::vector<double> &dx,
                        const std::vector<double> &x_new, double scale, double threshold,
                        const W &wf, int workers, std::vector<double> &exact_z)
    {
        if (records.size() % record_bytes != 0)
            throw std::runtime_error("Corrupted MPI hash batch record size.");
        workers = std::max(1, workers);
        worker_count_ = workers;
        const size_t record_count = records.size() / record_bytes;
        // Four shards per worker give idle threads more work to take when
        // records hash unevenly. Small batches need at most one shard per record.
        const int shard_count = workers == 1 ? 1 : static_cast<int>(std::min(
            {static_cast<size_t>(workers) * 4, std::max<size_t>(1, record_count),
             static_cast<size_t>(std::numeric_limits<int>::max())}));
        shards_.resize(static_cast<size_t>(shard_count));
        for (auto &shard : shards_)
        {
            shard.pending.clear();
            shard.offsets.clear();
            shard.exact_z.assign(dx.size(), 0.0);
            shard.kept.clear();
        }

        // Hash each target to one shard so only one worker handles its updates.
        // Prefix sums give input blocks disjoint ranges in each shard; filling
        // those ranges in input order also fixes the floating-point sum order.
        typename W::hasher hash;
        // Input blocks split the scan evenly; their count is independent of
        // the number of shards used for the later hash-table updates.
        const int block_count = workers;
        std::vector<size_t> block_counts(
            static_cast<size_t>(block_count) * shard_count, 0);
        int invalid_index = 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(block_count) schedule(static) reduction(|:invalid_index)
#endif
        for (int b = 0; b < block_count; ++b)
        {
            const size_t begin = record_count * static_cast<size_t>(b) / block_count;
            const size_t end = record_count * static_cast<size_t>(b + 1) / block_count;
            for (size_t i = begin; i < end; ++i)
            {
                const auto *src = records.data() + i * record_bytes;
                int p = 0;
                std::memcpy(&p, src + determinant_bytes<Det>(), sizeof(p));
                if (p < 0 || static_cast<size_t>(p) >= dx.size())
                    invalid_index = 1;
                if (workers == 1)
                    continue;
                Det det = unpack_determinant<Det>(src);
                size_t shard = robin_hood::hash_int(hash(det)) % shards_.size();
                ++block_counts[static_cast<size_t>(b) * shard_count + shard];
            }
        }
        // Throw on the calling thread, before any selected-index access.
        if (invalid_index)
            throw std::runtime_error("Corrupted MPI hash batch selected index.");
        std::vector<size_t> block_offsets(
            static_cast<size_t>(block_count) * shard_count, 0);
        for (int shard = 0; shard < shard_count; ++shard)
        {
            size_t prefix = 0;
            for (int b = 0; b < block_count; ++b)
            {
                block_offsets[static_cast<size_t>(b) * shard_count + shard] = prefix;
                prefix += block_counts[static_cast<size_t>(b) * shard_count + shard];
            }
            shards_[static_cast<size_t>(shard)].offsets.resize(prefix);
        }
#ifdef _OPENMP
#pragma omp parallel for num_threads(block_count) schedule(static)
#endif
        for (int b = 0; b < block_count; ++b)
        {
            if (workers == 1)
                continue;
            std::vector<size_t> local_counts(static_cast<size_t>(shard_count), 0);
            const size_t begin = record_count * static_cast<size_t>(b) / block_count;
            const size_t end = record_count * static_cast<size_t>(b + 1) / block_count;
            for (size_t i = begin; i < end; ++i)
            {
                const auto *src = records.data() + i * record_bytes;
                Det det = unpack_determinant<Det>(src);
                size_t shard = robin_hood::hash_int(hash(det)) % shards_.size();
                size_t pos = block_offsets[static_cast<size_t>(b) * shard_count + shard]
                           + local_counts[shard]++;
                shards_[shard].offsets[pos] = i * record_bytes;
            }
        }

        // A finished worker can take another shard. Each shard still has only
        // one writer, even if OpenMP supplies fewer threads than requested.
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
#endif
        for (int s = 0; s < shard_count; ++s)
        {
            auto &shard = shards_[static_cast<size_t>(s)];
            const size_t count = workers == 1 ? records.size() / record_bytes
                                               : shard.offsets.size();
            for (size_t i = 0; i < count; ++i)
            {
                const size_t offset = workers == 1 ? i * record_bytes : shard.offsets[i];
                const auto *src = records.data() + offset;
                Det det;
                int p = 0;
                double hij = 0.0;
                ColumnRecord<Det>::read(src, det, p, hij);
                auto insertion = shard.pending.try_emplace(det);
                auto &entry = insertion.first->second;
                if (insertion.second)
                {
                    // Snapshot target x and z before applying the batch.
                    auto value = wf.local_get_value_or_zero(det);
                    entry.x = value[0];
                    entry.old_z = value[1];
                }
                const size_t source = static_cast<size_t>(p);
                const double dz = hij * dx[source];
                bool keep = entry.x != 0.0 || entry.old_z != 0.0;
                if constexpr (Compressed)
                    keep = keep || std::fabs(scale * (hij * x_new[source])) > threshold;
                else
                    keep = keep || dz != 0.0;
                if (keep)
                {
                    entry.dz += dz;
                    entry.keep = true;
                }
                // Exact selected z uses every received matrix element.
                shard.exact_z[source] += hij * entry.x;
            }
        }
        size_t unique = 0;
        exact_z.assign(dx.size(), 0.0);
        for (const auto &shard : shards_)
        {
            unique += shard.pending.size();
            for (size_t p = 0; p < dx.size(); ++p)
                exact_z[p] += shard.exact_z[p];
        }
        return unique;
    }

public:
    // Apply each target's accumulated dz, then return the number of targets
    // written. Keep candidate-set insertion and the shared z count update until
    // all shard writes have finished.
    template <typename CandidateSet>
    size_t flush(W &wf, CandidateSet &candidates)
    {
        const int shard_count = static_cast<int>(shards_.size());
        // Serial containers may be used with OpenMP column generation too.
#if defined(_OPENMP) && !defined(CDFCI_SOLVER_SERIAL)
#pragma omp parallel for num_threads(worker_count_) schedule(dynamic, 1)
#endif
        for (int s = 0; s < shard_count; ++s)
        {
            auto &shard = shards_[static_cast<size_t>(s)];
            count_delta_type count_delta = 0;
            for (const auto &item : shard.pending)
            {
                const auto &entry = item.second;
                // Admission was decided per source during prepare().
                if (entry.keep)
                {
                    Det det = item.first;
                    // Each target belongs to one shard, so its table update
                    // has one writer. Collect the size change per shard.
                    count_delta += wf.local_add_z_and_get_size_delta(det, entry.dz);
                    shard.kept.push_back(det);
                }
            }
            shard.z_count_delta = count_delta;
        }
        // All shard writes have finished; apply their combined size_z change once.
        count_delta_type z_count_delta = 0;
        for (const auto &shard : shards_)
            z_count_delta += shard.z_count_delta;
        wf.apply_z_count_delta(z_count_delta);
        // Insert candidates after the parallel loop; the set has no lock.
        size_t writes = 0;
        for (const auto &shard : shards_)
        {
            writes += shard.kept.size();
            for (const auto &det : shard.kept)
                candidates.insert(det);
        }
        return writes;
    }
};

} // namespace cdfci_mpi
#endif

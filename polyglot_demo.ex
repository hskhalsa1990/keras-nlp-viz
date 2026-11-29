# Polyglot demo (Elixir): LCG random numbers -> attention, naive matmul, logistic regression
# Run: elixir polyglot_demo.ex
defmodule Rng do
  import Bitwise
  @mask (1 <<< 64) - 1
  def new(seed), do: seed
  def nxt(state) do
    s = rem(state * 6364136223846793005 + 1442695040888963407, @mask + 1)
    x = (s >>> 11) / 9007199254740992.0 - 0.5
    {x, s}
  end
end

defmodule Demo do
  def mat(state, r, c) do
    {rows, st} = Enum.map_reduce(1..r, state, fn _, s ->
      Enum.map_reduce(1..c, s, fn _, s2 -> Rng.nxt(s2) end)
    end)
    {rows, st}
  end

  def dot(a, b), do: Enum.zip(a, b) |> Enum.reduce(0.0, fn {x, y}, acc -> acc + x * y end)

  def softmax(xs) do
    m = Enum.max(xs)
    es = Enum.map(xs, fn x -> :math.exp(x - m) end)
    z = Enum.sum(es)
    Enum.map(es, &(&1 / z))
  end

  def run do
    {q, s1} = mat(42, 64, 32)
    {k, s2} = mat(s1, 64, 32)
    {v, _} = mat(s2, 64, 32)
    kt = k
    o = for qi <- q do
      sc = Enum.map(kt, fn kj -> dot(qi, kj) / :math.sqrt(32) end)
      Enum.zip(softmax(sc), v)
      |> Enum.reduce(List.duplicate(0.0, 32), fn {p, vj}, acc ->
        Enum.zip_with(acc, vj, fn a, b -> a + p * b end)
      end)
    end
    total = o |> List.flatten() |> Enum.sum()
    [r0 | _] = o
    IO.puts(:io_lib.format("attention_sum=~.6f first=~.6f ~.6f ~.6f", [total, Enum.at(r0, 0), Enum.at(r0, 1), Enum.at(r0, 2)]) |> IO.iodata_to_binary())
    IO.puts("note: Elixir matmul timing omitted in this draft; see LANGUAGE_STATUS.md")
  end
end

Demo.run()

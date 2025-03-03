from fedot.core.visualisation.pipeline_specific_visuals import PipelineVisualizer
from golem.core.adapter import DirectAdapter
from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
from golem.visualisation.opt_viz import PlotTypesEnum
from golem.visualisation.opt_viz_extra import visualise_pareto
from matplotlib import pyplot as plt

from nas.graph.base_graph import NasGraph
from nas.graph.node.adapter import NasNodeOperatorAdapter
from nas.graph.node.nas_graph_node import NasNode
from nas.graph.node.nas_node_params import NasNodeFactory
from nas.repository.layer_types_enum import LayersPoolEnum
from nas.utils.utils import project_root

# path = project_root() / "_results/debug/master_2/2024-08-09_23-30-56/history.json"
# path = r"D:\dev\aim\nas_kan_results\_results\smaller-kans-mnist\history.json"
path = r"C:\dev\aim\nas_kan_results\_results\cifar-thorough-cnn-cifar10\history.json"

history = OptHistory.load(path)

print(history)

# Analyze if there is a graph in the history that has arity 2 at least for one node:
for generation in history.individuals:
    for ind in generation:
        graph = ind.graph
        for node in graph.nodes:
            if len(node.nodes_from) >= 2:
                print(f"Arity 2 node found in graph: {graph}, {node.uid}")
                break

# Check if some of the nodes are kan_linear:
from visualize_comparisons import get_individual_dump
linear_count = 0

for ind in get_individual_dump(history):
    graph = ind.graph
    for node in graph.nodes:
        if node.content["name"] == "kan_linear":
            print(f"KANLinear node found in graph: {graph}, {node.uid}")
            linear_count += 1
            break

        if node.content["name"] == "linear":
            print(f"Linear node found in graph: {graph}, {node.uid}")
            linear_count += 1
            break

print(f"Percentage of graphs containing linear layers: {linear_count / len(get_individual_dump(history))}")

# Plot hist of total parameter count or flops for all individuals in the history:
values = []
for generation in history.individuals:
    for ind in generation:
        values.append(ind.fitness.values[1])
        # values.append(DirectAdapter(base_graph_class=NasGraph, base_node_class=NasNode).restore(
        #     ind.graph).get_singleton_node_by_name('flatten').content["total_model_flops"])

from seaborn import histplot, distplot, displot

histplot(values, log_scale=True, bins=5)
plt.show()
# displot(values, log_scale=True, bins=5)
# plt.show()

# history.show(PlotTypesEnum.operations_animated_bar)
# history.show(PlotTypesEnum.operations_kde)
# history.show(PlotTypesEnum.fitness_line_interactive)

visualise_pareto(
    history.final_choices.data, show=True, objectives_names=("LogLoss", "Parameters")
)

print(history.get_leaderboard())
# 
for chosen in history.final_choices:
    graph = chosen.graph
    PipelineVisualizer(chosen.graph).visualise()

    flatten = graph.root_node
    assert flatten.name == "flatten"
    assert len(graph.root_node.nodes_from) == 1
    last_conv = graph.root_node.nodes_from[0]
    graph.disconnect_nodes(last_conv, flatten)

    ada_pool_type = LayersPoolEnum.adaptive_pool2d
    ada_pooling_node_params = NasNodeFactory().get_node_params(ada_pool_type, out_shape=(1, 1), mode="average")
    adaptive_pooling_node = NasNode(content={'name': ada_pool_type.value, 'params': ada_pooling_node_params}, nodes_from=[last_conv])
    graph.add_node(adaptive_pooling_node)
    graph.connect_nodes(adaptive_pooling_node, flatten)

    PipelineVisualizer(chosen.graph).visualise()
